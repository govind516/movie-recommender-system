"""Data loading, leakage-safe splitting, and model fitting for evaluation.

Leakage contract (see docs/implementation_report.md):
  * ``content_topk``-style signals use only TMDB metadata (no rating leakage).
  * SVD factors, item biases, global mean, and CF neighbors are ALWAYS fit on
    the training ratings only.
  * User fold-in uses only the user's training interactions.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

import build_data


def load_movies(movies_path, credits_path):
    stemmer = build_data.PorterStemmer()
    return build_data.load_tmdb(movies_path, credits_path, stemmer)


def load_ratings(ratings_path, links_path, tmdb_ids):
    return build_data.load_ratings(ratings_path, links_path, set(tmdb_ids))


def pos_by_tmdb(tmdb_order):
    return {tmdb: i for i, tmdb in enumerate(tmdb_order)}


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #

def random_split(ratings, train_frac=0.8, val_frac=0.1, seed=42):
    """Random (shuffled) 3-way split. Secondary benchmark protocol."""
    shuffled = ratings.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = shuffled.iloc[:n_train]
    val = shuffled.iloc[n_train : n_train + n_val]
    test = shuffled.iloc[n_train + n_val :]
    return train, val, test


def per_user_temporal_split(ratings, leave_last=1, val_last=1, min_history=5):
    """Per-user temporal holdout. PRIMARY evaluation protocol.

    For every eligible user (>= ``min_history + val_last + leave_last``
    interactions), sort by timestamp and hold out:
        test : the latest ``leave_last`` interactions
        val  : the ``val_last`` interactions immediately before test
        train: everything earlier

    Returns (train, val, test, excluded) where ``excluded`` describes users
    removed and why.
    """
    train_rows, val_rows, test_rows = [], [], []
    excluded = {"below_min_history": 0, "insufficient_tail": 0}
    ratings = ratings.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    for _, group in ratings.groupby("userId", sort=False):
        if len(group) < min_history + val_last + leave_last:
            excluded["below_min_history"] += 1
            continue
        test_part = group.iloc[len(group) - leave_last :]
        val_part = group.iloc[
            len(group) - leave_last - val_last : len(group) - leave_last
        ]
        train_part = group.iloc[: len(group) - leave_last - val_last]
        if len(test_part) == 0 or len(train_part) == 0:
            excluded["insufficient_tail"] += 1
            continue
        train_rows.append(train_part)
        val_rows.append(val_part)
        test_rows.append(test_part)
    return (
        pd.concat(train_rows) if train_rows else ratings.iloc[0:0],
        pd.concat(val_rows) if val_rows else ratings.iloc[0:0],
        pd.concat(test_rows) if test_rows else ratings.iloc[0:0],
        excluded,
    )


# --------------------------------------------------------------------------- #
# Train-only model fitting
# --------------------------------------------------------------------------- #

def fit_svd(train, movie_id_to_tmdb, tmdb_order, n_factors=50, seed=42):
    """Fit SVD + item biases on training ratings ONLY.

    Returns (factors, item_bias, global_mean, catalog) where ``catalog`` is the
    array of TMDB row positions that have at least one training rating.
    """
    user_ids = sorted(train["userId"].unique())
    user_index = {u: i for i, u in enumerate(user_ids)}
    items = sorted(movie_id_to_tmdb)
    item_index = {m: i for i, m in enumerate(items)}

    row = [user_index[u] for u in train["userId"]]
    col = [item_index[m] for m in train["movieId"]]
    data = train["rating"].to_numpy(dtype=np.float32)
    matrix = sp.csr_matrix((data, (row, col)), shape=(len(user_ids), len(items)))
    global_mean = float(data.mean())

    centered = matrix.tocsc().copy()
    centered.data -= global_mean
    centered = centered.tocsr()
    svd = TruncatedSVD(n_components=n_factors, random_state=seed)
    svd.fit(centered)

    pos_of = pos_by_tmdb(tmdb_order)
    item_bias = np.zeros(len(tmdb_order), dtype=np.float64)
    factors = np.zeros((len(tmdb_order), n_factors), dtype=np.float32)
    rated_movie_ids = set(train["movieId"].unique())
    for movie_id, position in item_index.items():
        if movie_id not in rated_movie_ids:
            continue
        tmdb = movie_id_to_tmdb[movie_id]
        p = pos_of[tmdb]
        column = matrix[:, position].toarray().ravel()
        item_bias[p] = float(column[column > 0].mean()) - global_mean
        factors[p] = svd.components_.T[position]

    catalog = np.array([i for i, b in enumerate(item_bias) if b != 0], dtype=np.int64)
    return factors, item_bias.astype(np.float32), global_mean, catalog


def content_vectors(movies, max_features=5000, seed=None):
    """Metadata-only TF-IDF content vectors (row-normalized). No rating leakage."""
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    tfidf = vectorizer.fit_transform(movies["tags"])
    norms = np.sqrt(np.asarray(tfidf.multiply(tfidf).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return (tfidf.multiply(1.0 / norms[:, None])).tocsr(), vectorizer


def content_similarity_to_profile(tfidf_norm, rows, movie_id_to_tmdb, pos_of, center=3.0):
    """Weighted TF-IDF taste profile from a user's training rows; returns the
    cosine similarity of every movie to that profile (metadata-only)."""
    profile = np.zeros(tfidf_norm.shape[1], dtype=np.float32)
    for _, r in rows.iterrows():
        tmdb = movie_id_to_tmdb.get(r["movieId"])
        p = pos_of.get(tmdb)
        if p is not None:
            profile += (r["rating"] - center) * tfidf_norm[p].toarray().ravel()
    sim = np.asarray(profile @ tfidf_norm.T).ravel()
    if np.isnan(sim).any():
        sim = np.nan_to_num(sim, nan=0.0)
    return sim


def popularity_scores(movies):
    """Metadata-only popularity prior (TMDB vote/popularity, NOT MovieLens)."""
    return build_data.popularity_scores(movies)


def fold_in_user_vector(rows, movie_id_to_tmdb, pos_of, factors, item_bias, global_mean, catalog_set):
    """Latent user vector from the user's TRAINING interactions only."""
    user_vector = np.zeros(factors.shape[1], dtype=np.float32)
    for _, r in rows.iterrows():
        tmdb = movie_id_to_tmdb.get(r["movieId"])
        p = pos_of.get(tmdb)
        if p is not None and p in catalog_set:
            user_vector += (r["rating"] - global_mean - item_bias[p]) * factors[p]
    return user_vector


def user_history_map(rows, movie_id_to_tmdb, pos_of):
    """Set of catalog positions the user has already interacted with."""
    seen = set()
    for _, r in rows.iterrows():
        tmdb = movie_id_to_tmdb.get(r["movieId"])
        p = pos_of.get(tmdb)
        if p is not None:
            seen.add(p)
    return seen


def relevant_set(test_rows, movie_id_to_tmdb, pos_of, threshold=4.0):
    return {
        pos_of[tmdb]
        for tmdb in test_rows[test_rows["rating"] >= threshold]["movieId"].map(movie_id_to_tmdb)
        if tmdb in pos_of
    }