"""Pure hybrid recommendation logic, independent of the Streamlit UI.

Runtime only needs numpy + pandas (all heavy computation happens at build
time in build_data.py). Provides:

  - recommend_for_movie:  hybrid top-K for a chosen movie
                          (content TF-IDF + SVD collaborative + popularity)
  - recommend_for_profile: personalized top-K from a set of user ratings
                           (SVD fold-in blended with content profile)

Fallback behavior (explicit):
  - Unknown movie title        -> returns [] (caller shows a friendly message)
  - Movie with no usable
    content/collaborative
    neighbors                 -> returns top-N by popularity
  - Sparse profile / weak
    user fold-in              -> CF influence is reduced (adaptive alpha),
                                 content + popularity dominate
"""

import os
import pickle
from pathlib import Path

import numpy as np

ARTIFACTS_DIR = Path(os.environ.get("MOVIE_ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts"))
DEFAULT_ALPHA = 0.5  # tuned on the validation split (see reports/tune_hybrid_*)
MIN_CF_RATINGS = 3  # below this, collaborative influence is dampened
POPULARITY_WEIGHT = 0.15  # small popularity prior in profile blending
PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750?text=No+Poster+Available"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_API_URL = "https://api.themoviedb.org/3/movie"
HTTP_TIMEOUT = 5


def load_data():
    with open(ARTIFACTS_DIR / "movies.pkl", "rb") as f:
        movies = pickle.load(f)
    with open(ARTIFACTS_DIR / "content_topk.pkl", "rb") as f:
        content = pickle.load(f)
    with open(ARTIFACTS_DIR / "cf_topk.pkl", "rb") as f:
        cf = pickle.load(f)
    with open(ARTIFACTS_DIR / "item_factors.pkl", "rb") as f:
        item_factors = pickle.load(f)
    return movies, content, cf, item_factors


def get_movie_index(movies, title):
    matches = movies.index[movies["title"] == title].tolist()
    return matches[0] if matches else None


def _row(movies, index):
    row = movies.iloc[index]
    year = row.get("year")
    return {
        "title": row["title"],
        "year": int(year) if year is not None and year == year else None,
        "overview": row["overview"],
        "genres": row["genres"],
        "vote_average": row["vote_average"],
        "popularity_score": float(row["popularity_score"]),
        "ml_rating_mean": float(row["ml_rating_mean"]) if row["ml_rating_count"] > 0 else None,
        "ml_rating_count": int(row["ml_rating_count"]),
        "movie_id": row["movie_id"],
    }


def recommend_for_movie(title, count=5, alpha=DEFAULT_ALPHA):
    movies, content, cf, _ = load_data()
    index = get_movie_index(movies, title)
    if index is None:
        return []

    candidates = {}
    for neighbor, score in zip(content["indices"][index], content["scores"][index]):
        if neighbor >= 0 and score > 0:
            candidates.setdefault(int(neighbor), {"content": float(score), "cf": 0.0})
    for neighbor, score in zip(cf["indices"][index], cf["scores"][index]):
        if neighbor >= 0 and score > 0:
            candidates.setdefault(int(neighbor), {"content": 0.0, "cf": float(score)})

    scored = []
    for candidate, weights in candidates.items():
        content_score, cf_score = weights["content"], weights["cf"]
        has_content = content_score > 0
        has_cf = cf_score > 0
        if not has_content and not has_cf:
            continue
        score = alpha * cf_score + (1 - alpha) * content_score if has_cf else content_score
        popularity = 0.8 + 0.4 * movies.iloc[candidate]["popularity_score"]
        scored.append(
            (score * popularity, candidate, has_content, has_cf, score)
        )

    # Fallback: no usable neighbors (missing/empty content metadata) -> popularity.
    if not scored:
        scored = sorted(
            (movies.iloc[i]["popularity_score"], i, False, False, 0.0)
            for i in movies.index
        )
        scored = scored[-count:][::-1]

    scored.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score, candidate, has_content, has_cf, raw in scored[:count]:
        movie = _row(movies, candidate)
        if has_content and has_cf:
            movie["matched_via"] = "content + collaborative"
        elif has_cf:
            movie["matched_via"] = "collaborative (users who liked this also liked)"
        else:
            movie["matched_via"] = "content-based similarity"
        movie["score"] = round(raw, 4)
        results.append(movie)
    return results


def _content_profile(movies, content, ratings):
    """Map of candidate index -> weighted content similarity from rated movies."""
    profile = {}
    for index, rating in ratings.items():
        for neighbor, score in zip(content["indices"][index], content["scores"][index]):
            if neighbor >= 0 and score > 0:
                profile[neighbor] = profile.get(neighbor, 0.0) + rating * float(score)
    return profile


def _normalize(values):
    if not values:
        return {}
    low = min(values.values())
    high = max(values.values())
    span = high - low
    if span <= 0:
        return {k: 1.0 for k in values}
    return {k: (v - low) / span for k, v in values.items()}


def recommend_for_profile(user_ratings, count=5, alpha=DEFAULT_ALPHA):
    """user_ratings: list of (title, rating) tuples, rating in 0.5..5.0.

    Ranked by the SVD user-item interaction term (the personalized component)
    plus a small popularity prior; pure SVD predicted-ratings rank poorly
    because they are dominated by per-item bias.

    Adaptive alpha: if too few of the user's rated movies are in the
    collaborative catalog, or the fold-in latent vector is weak, collaborative
    influence is reduced and content + popularity dominate.
    """
    movies, content, cf, item_factors = load_data()
    ratings = {}
    for title, rating in user_ratings:
        index = get_movie_index(movies, title)
        if index is not None:
            ratings[index] = float(rating)
    if not ratings:
        return []

    content_profile = _content_profile(movies, content, ratings)

    factors = item_factors["factors"]
    item_bias = item_factors["item_bias"]
    global_mean = item_factors["global_mean"]
    catalog_set = set(item_factors["catalog"].tolist())

    interaction = np.zeros(len(factors), dtype=np.float32)
    user_vector = None
    rated_in_catalog = [index for index in ratings if index in catalog_set]
    if rated_in_catalog:
        user_vector = np.zeros(factors.shape[1], dtype=np.float32)
        for index in rated_in_catalog:
            user_vector += (ratings[index] - global_mean - item_bias[index]) * factors[index]
        interaction = factors @ user_vector

    max_abs_bias = float(np.abs(item_bias[list(catalog_set)]).max()) if catalog_set else 1.0
    popularity_prior = 0.15 * item_bias / max(max_abs_bias, 1e-9)

    cf_score = interaction + popularity_prior
    predicted_rating = global_mean + item_bias + interaction

    # Adaptive alpha: weak personalization -> reduce collaborative influence.
    cf_strength = float(np.linalg.norm(user_vector)) if user_vector is not None else 0.0
    effective_alpha = alpha if (rated_in_catalog and cf_strength > 1e-3) else 0.0
    if len(rated_in_catalog) < MIN_CF_RATINGS:
        effective_alpha *= len(rated_in_catalog) / MIN_CF_RATINGS

    candidates = set(catalog_set) | set(content_profile.keys())
    candidates -= set(ratings.keys())

    cf_norm = _normalize({c: float(cf_score[c]) for c in candidates if c in catalog_set})
    content_norm = _normalize({c: float(content_profile[c]) for c in candidates if c in content_profile})
    pop_norm = _normalize({c: float(movies.iloc[c]["popularity_score"]) for c in candidates})

    results = {}
    for candidate in candidates:
        has_cf = candidate in cf_norm
        has_content = candidate in content_norm
        if has_cf and has_content:
            results[candidate] = (
                effective_alpha * cf_norm[candidate]
                + (1 - effective_alpha) * content_norm[candidate]
                + POPULARITY_WEIGHT * pop_norm[candidate]
            )
        elif has_cf:
            results[candidate] = effective_alpha * cf_norm[candidate] + (1 - effective_alpha) * pop_norm[candidate]
        else:
            results[candidate] = content_norm[candidate] + POPULARITY_WEIGHT * pop_norm[candidate]

    if not results:
        return []

    ranked = sorted(results.items(), key=lambda item: item[1], reverse=True)
    output = []
    for candidate, score in ranked[:count]:
        movie = _row(movies, candidate)
        in_catalog = candidate in catalog_set
        movie["matched_via"] = (
            "collaborative (your ratings)" if in_catalog else "content-based similarity"
        )
        movie["score"] = round(score, 4)
        if in_catalog:
            movie["predicted_rating"] = round(float(predicted_rating[candidate]), 2)
        output.append(movie)
    return output


def _fetch_poster(movie_id, api_key, session):
    if not api_key:
        return PLACEHOLDER_POSTER
    import requests

    try:
        response = session.get(
            f"{TMDB_API_URL}/{movie_id}",
            params={"api_key": api_key, "language": "en-US"},
            timeout=HTTP_TIMEOUT,
        )
        response.raise_for_status()
        poster_path = response.json().get("poster_path")
        if poster_path:
            return f"{TMDB_IMAGE_BASE}/{poster_path}"
    except (requests.RequestException, ValueError):
        pass
    return PLACEHOLDER_POSTER


def fetch_posters(movie_ids, api_key):
    if not movie_ids:
        return []
    from concurrent.futures import ThreadPoolExecutor

    import requests

    session = requests.Session()
    session.headers.update({"Accept": "application/json"})
    with ThreadPoolExecutor(max_workers=min(8, len(movie_ids))) as pool:
        return list(
            pool.map(lambda movie_id: _fetch_poster(movie_id, api_key, session), movie_ids)
        )