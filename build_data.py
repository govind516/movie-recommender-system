"""Build the hybrid movie recommender artifacts.

Combines:
  1. Content-based signals from TMDB metadata (TF-IDF over overview/genres/
     keywords/cast/crew + cosine similarity).
  2. Collaborative signals from MovieLens latest-small user ratings
     (Truncated SVD matrix factorization -> latent item factors -> item-item
     cosine similarity, plus latent factors for user fold-in personalization).
  3. A popularity prior (Bayesian vote average + TMDB popularity).

Everything is precomputed into compact top-K artifacts so the deployed app
only needs numpy/pandas at runtime (no sklearn/torch).

Outputs (indexed consistently by row position in movies.pkl):
    movies.pkl           - metadata + popularity + MovieLens stats
    content_topk.pkl     - {indices, scores} TF-IDF neighbors, shape (N, TOP_K)
    cf_topk.pkl          - {indices, scores} SVD latent neighbors, shape (N, TOP_K)
    item_factors.pkl     - {factors, item_bias, global_mean} for user fold-in
    metadata.json        - version/seed/params/coverage manifest

Usage:
    python build_data.py [--movies data/tmdb_5000_movies.csv]
                         [--credits data/tmdb_5000_credits.csv]
                         [--ratings data/ml-latest-small/ratings.csv]
                         [--links data/ml-latest-small/links.csv]
                         [--top-k 20] [--factors 50] [--outdir artifacts]
"""

import argparse
import ast
import json
import os
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
from nltk.stem.porter import PorterStemmer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MIN_USER_RATINGS = 5
MIN_VOTES = 100


def parse_names(obj):
    return [entry["name"] for entry in ast.literal_eval(obj)]


def parse_cast(obj):
    names = []
    for entry in ast.literal_eval(obj):
        if len(names) >= 3:
            break
        names.append(entry["name"])
    return names


def parse_director(obj):
    for entry in ast.literal_eval(obj):
        if entry.get("job") == "Director":
            return [entry["name"]]
    return []


def remove_spaces(values):
    return [value.replace(" ", "") for value in values]


def stem(text, stemmer):
    return " ".join(stemmer.stem(word) for word in text.split())


def top_k_from_similarity(similarity, top_k):
    n = similarity.shape[0]
    neighbor_count = min(top_k, n - 1)
    indices = np.full((n, neighbor_count), -1, dtype=np.int64)
    scores = np.zeros((n, neighbor_count), dtype=np.float32)
    for i in range(n):
        order = np.argsort(-similarity[i])
        order = order[order != i]
        keep = order[:neighbor_count]
        indices[i, : len(keep)] = keep
        scores[i, : len(keep)] = similarity[i, keep]
    return indices, scores


def load_tmdb(movies_path, credits_path, stemmer):
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    movies = movies.merge(credits, on="title")
    movies = movies[
        [
            "movie_id",
            "title",
            "overview",
            "genres",
            "keywords",
            "cast",
            "crew",
            "release_date",
            "vote_average",
            "vote_count",
            "popularity",
        ]
    ]
    movies.dropna(subset=["overview", "genres", "keywords", "cast", "crew"], inplace=True)

    movies["genres"] = movies["genres"].apply(parse_names)
    movies["keywords"] = movies["keywords"].apply(parse_names)
    movies["cast"] = movies["cast"].apply(parse_cast)
    movies["crew"] = movies["crew"].apply(parse_director)
    movies["overview"] = movies["overview"].apply(lambda text: text.split())

    for column in ("genres", "keywords", "cast", "crew"):
        movies[column] = movies[column].apply(remove_spaces)

    movies["tags"] = (
        movies["overview"] + movies["genres"] + movies["keywords"] + movies["cast"] + movies["crew"]
    )
    movies["tags"] = movies["tags"].apply(lambda words: " ".join(words).lower())
    movies["tags"] = movies["tags"].apply(stem, stemmer=stemmer)
    return movies


def load_ratings(ratings_path, links_path, tmdb_ids):
    ratings = pd.read_csv(ratings_path)
    links = pd.read_csv(links_path)
    links = links.dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)

    valid_tmdb = set(tmdb_ids)
    links = links[links["tmdbId"].isin(valid_tmdb)]
    movie_id_to_tmdb = dict(zip(links["movieId"], links["tmdbId"]))
    tmdb_to_movie_id = dict(zip(links["tmdbId"], links["movieId"]))

    ratings = ratings[ratings["movieId"].isin(movie_id_to_tmdb)]
    counts = ratings.groupby("userId")["movieId"].count()
    keep_users = set(counts[counts >= MIN_USER_RATINGS].index)
    ratings = ratings[ratings["userId"].isin(keep_users)]
    return ratings, movie_id_to_tmdb, tmdb_to_movie_id


def fit_svd(ratings, movie_id_to_tmdb, tmdb_order, n_factors):
    user_ids = sorted(ratings["userId"].unique())
    user_index = {user: i for i, user in enumerate(user_ids)}
    items = sorted(movie_id_to_tmdb)
    item_index = {movie_id: i for i, movie_id in enumerate(items)}

    row = [user_index[u] for u in ratings["userId"]]
    col = [item_index[m] for m in ratings["movieId"]]
    data = ratings["rating"].to_numpy(dtype=np.float32)
    matrix = sp.csr_matrix((data, (row, col)), shape=(len(user_ids), len(items)))
    global_mean = float(data.mean())

    centered = matrix.tocsc().copy()
    centered.data -= global_mean
    centered = centered.tocsr()

    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    svd.fit(centered)
    latent = svd.components_.T  # items x factors

    item_bias = np.zeros(len(tmdb_order))
    rated_movie_ids = set(ratings["movieId"].unique())
    for movie_id, position in item_index.items():
        tmdb = movie_id_to_tmdb[movie_id]
        pos = tmdb_order.index(tmdb)
        if movie_id not in rated_movie_ids:
            continue
        ratings_item = matrix[:, position].toarray().ravel()
        item_bias[pos] = float(ratings_item[ratings_item > 0].mean()) - global_mean

    factors = np.zeros((len(tmdb_order), n_factors), dtype=np.float32)
    for movie_id, position in item_index.items():
        tmdb = movie_id_to_tmdb[movie_id]
        pos = tmdb_order.index(tmdb)
        factors[pos] = latent[position]

    return factors, item_bias, global_mean


def popularity_scores(movies):
    vote_average = movies["vote_average"].fillna(0).to_numpy(dtype=np.float64)
    vote_count = movies["vote_count"].fillna(0).to_numpy(dtype=np.float64)
    popularity = movies["popularity"].fillna(0).to_numpy(dtype=np.float64)

    global_mean = vote_average[vote_count > 0].mean()
    bayes = (vote_count * vote_average + MIN_VOTES * global_mean) / (vote_count + MIN_VOTES)

    def _normalize(values):
        low, high = values.min(), values.max()
        span = high - low
        if span <= 0:
            return np.zeros_like(values)
        return (values - low) / span

    score = 0.6 * _normalize(bayes) + 0.4 * _normalize(np.log1p(popularity))
    return score


def build(movies_path, credits_path, ratings_path, links_path, top_k, n_factors):
    stemmer = PorterStemmer()
    movies = load_tmdb(movies_path, credits_path, stemmer)
    tmdb_order = movies["movie_id"].tolist()

    ratings, movie_id_to_tmdb, tmdb_to_movie_id = load_ratings(
        ratings_path, links_path, set(tmdb_order)
    )

    # Content similarity (TF-IDF)
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf = vectorizer.fit_transform(movies["tags"])
    content_sim = cosine_similarity(tfidf)
    content_indices, content_scores = top_k_from_similarity(content_sim, top_k)
    del content_sim

    # Collaborative factors + item bias
    factors, item_bias, global_mean = fit_svd(ratings, movie_id_to_tmdb, tmdb_order, n_factors)

    # CF item-item similarity from latent factors (only rows with ratings)
    cf_indices = np.full((len(tmdb_order), top_k), -1, dtype=np.int64)
    cf_scores = np.zeros((len(tmdb_order), top_k), dtype=np.float32)
    rated_positions = [i for i, bias in enumerate(item_bias) if bias != 0]
    if rated_positions:
        latent_subset = factors[rated_positions]
        cf_sim = cosine_similarity(latent_subset)
        subset_indices, subset_scores = top_k_from_similarity(cf_sim, top_k)
        for local_pos, global_pos in enumerate(rated_positions):
            cf_indices[global_pos] = subset_indices[local_pos].copy()
            cf_scores[global_pos] = subset_scores[local_pos].copy()
        del cf_sim
    cf_indices[cf_indices >= 0] = np.array(rated_positions)[cf_indices[cf_indices >= 0]]

    # MovieLens per-movie stats + popularity
    ml_count = np.zeros(len(tmdb_order), dtype=np.int32)
    ml_mean = np.zeros(len(tmdb_order), dtype=np.float32)
    if len(ratings):
        grouped = (
            ratings.assign(tmdb=lambda df: df["movieId"].map(movie_id_to_tmdb))
            .groupby("tmdb")["rating"]
            .agg(["count", "mean"])
        )
        for tmdb, row in grouped.iterrows():
            pos = tmdb_order.index(tmdb)
            ml_count[pos] = int(row["count"])
            ml_mean[pos] = float(row["mean"])

    movies["ml_rating_count"] = ml_count
    movies["ml_rating_mean"] = ml_mean
    movies["popularity_score"] = popularity_scores(movies)

    display = pd.DataFrame(
        {
            "movie_id": movies["movie_id"],
            "title": movies["title"],
            "overview": movies["overview"].apply(lambda words: " ".join(words)),
            "genres": movies["genres"],
            "release_date": movies["release_date"],
            "year": pd.to_numeric(movies["release_date"].str[:4], errors="coerce"),
            "vote_average": movies["vote_average"],
            "vote_count": movies["vote_count"],
            "popularity": movies["popularity"],
            "popularity_score": movies["popularity_score"],
            "ml_rating_count": movies["ml_rating_count"],
            "ml_rating_mean": movies["ml_rating_mean"],
        }
    )

    return display, {
        "content": {"indices": content_indices, "scores": content_scores},
        "cf": {"indices": cf_indices, "scores": cf_scores},
        "item_factors": {
            "factors": factors,
            "item_bias": item_bias.astype(np.float32),
            "global_mean": float(global_mean),
            "catalog": np.array(rated_positions, dtype=np.int64),
        },
    }


def save(display, artifacts, outdir="artifacts"):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "movies.pkl"), "wb") as f:
        pickle.dump(display, f)
    with open(os.path.join(outdir, "content_topk.pkl"), "wb") as f:
        pickle.dump(artifacts["content"], f)
    with open(os.path.join(outdir, "cf_topk.pkl"), "wb") as f:
        pickle.dump(artifacts["cf"], f)
    with open(os.path.join(outdir, "item_factors.pkl"), "wb") as f:
        pickle.dump(artifacts["item_factors"], f)


def save_metadata(display, args, raw_ratings_n, ml_movies_n, outdir="artifacts"):
    import datetime

    n_matched = int((display["ml_rating_count"] > 0).sum())
    metadata = {
        "schema_version": 1,
        "dataset": "TMDB 5000 Movies + MovieLens latest-small",
        "dataset_version": "tmdb_5000 (kaggle) / ml-latest-small (2018-04)",
        "n_movies": int(len(display)),
        "n_matched_movies": n_matched,
        "n_ml_movies": int(ml_movies_n),
        "n_ratings_ml": int(raw_ratings_n),
        "n_ratings_used": int(display["ml_rating_count"].sum()),
        "ratings_coverage_pct": float(
            100 * display["ml_rating_count"].sum() / raw_ratings_n
        ),
        "model_version": "hybrid-v2",
        "seed": 42,
        "top_k": int(args.top_k),
        "n_factors": int(args.factors),
        "min_user_ratings": int(MIN_USER_RATINGS),
        "min_votes": int(MIN_VOTES),
        "build_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(os.path.join(outdir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def _size(path):
    return f"{os.path.getsize(path) / 1024:.1f} KB"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movies", default="data/tmdb_5000_movies.csv")
    parser.add_argument("--credits", default="data/tmdb_5000_credits.csv")
    parser.add_argument("--ratings", default="data/ml-latest-small/ratings.csv")
    parser.add_argument("--links", default="data/ml-latest-small/links.csv")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--factors", type=int, default=50)
    parser.add_argument("--outdir", default="artifacts")
    args = parser.parse_args()

    print(f"Building artifacts (top-k={args.top_k}, factors={args.factors}) ...")
    display, artifacts = build(
        args.movies, args.credits, args.ratings, args.links, args.top_k, args.factors
    )
    save(display, artifacts, args.outdir)
    raw_ratings_n = int(pd.read_csv(args.ratings, usecols=["rating"]).shape[0])
    ml_movies_n = int(pd.read_csv(
        args.links if os.path.exists(args.links) else "data/ml-latest-small/movies.csv"
    ).shape[0])
    metadata = save_metadata(display, args, raw_ratings_n, ml_movies_n, args.outdir)

    print(f"Movies: {len(display)}")
    print(f"  matched MovieLens movies: {int((display['ml_rating_count'] > 0).sum())}")
    print(f"  total ratings used: {int(display['ml_rating_count'].sum())}")
    print(f"Dataset coverage:")
    print(f"  TMDB movies: {metadata['n_movies']}")
    print(f"  MovieLens movies: {metadata['n_ml_movies']}")
    print(f"  MovieLens ratings (full): {metadata['n_ratings_ml']}")
    print(f"  TMDB<->MovieLens matched movies: {metadata['n_matched_movies']}")
    print(f"  % of ratings covered by matched catalog: {metadata['ratings_coverage_pct']:.2f}%")
    movies_path = os.path.join(args.outdir, "movies.pkl")
    content_path = os.path.join(args.outdir, "content_topk.pkl")
    cf_path = os.path.join(args.outdir, "cf_topk.pkl")
    factors_path = os.path.join(args.outdir, "item_factors.pkl")
    metadata_path = os.path.join(args.outdir, "metadata.json")
    print(f"movies.pkl: {display.shape} -> {_size(movies_path)}")
    print(f"content_topk.pkl: {artifacts['content']['indices'].shape} -> {_size(content_path)}")
    print(f"cf_topk.pkl: {artifacts['cf']['indices'].shape} -> {_size(cf_path)}")
    print(f"item_factors.pkl: {artifacts['item_factors']['factors'].shape} -> {_size(factors_path)}")
    print(f"metadata.json written (model_version={metadata['model_version']}, seed={metadata['seed']})")


if __name__ == "__main__":
    main()