"""Leakage-safe evaluation runner for the hybrid recommender.

Evaluates popularity / content-only / SVD / hybrid over the FULL eligible
catalog (no negative sampling). All rating-derived quantities are fit on the
training split only; user fold-in uses training interactions only.

The returned ``user_arrays`` cache per-user score vectors so hyperparameter
tuning (scripts/tune_hybrid.py) can re-rank without recomputing the models.
"""

import numpy as np
import pandas as pd

import recsys.data as data
import recsys.metrics as metrics

EPS = 1e-9
MODEL_NAMES = ("popularity", "content", "svd", "hybrid")
RANKING_METRICS = ("precision", "recall", "ndcg", "hitrate")


def normalize(values):
    low, high = float(values.min()), float(values.max())
    span = high - low
    if span <= 0:
        return np.zeros_like(values, dtype=np.float64)
    return (values - low) / span


def fit_models(train, val, movies, movie_id_to_tmdb, tmdb_order, n_factors=50, seed=42):
    """Fit all train-only models; returns everything needed for scoring."""
    pos_of = data.pos_by_tmdb(tmdb_order)
    factors, item_bias, global_mean, catalog = data.fit_svd(
        train, movie_id_to_tmdb, tmdb_order, n_factors=n_factors, seed=seed
    )
    catalog_set = set(catalog.tolist())
    tfidf_norm, _ = data.content_vectors(movies)
    popularity_norm = data.popularity_scores(movies)
    popularity_norm = popularity_norm / (popularity_norm.max() + EPS)

    max_abs_bias = float(np.abs(item_bias[list(catalog_set)]).max()) if catalog_set else EPS
    bias_norm = item_bias / max(max_abs_bias, EPS)

    return {
        "pos_of": pos_of,
        "factors": factors,
        "item_bias": item_bias,
        "bias_norm": bias_norm,
        "global_mean": global_mean,
        "catalog": catalog,
        "catalog_set": catalog_set,
        "tfidf_norm": tfidf_norm,
        "popularity_norm": popularity_norm,
    }


def user_arrays(user_train_rows, user_test_rows, movie_id_to_tmdb, m):
    """Per-user score vectors + relevance/seen sets. Train rows only for history."""
    pos_of = m["pos_of"]
    seen = data.user_history_map(user_train_rows, movie_id_to_tmdb, pos_of)
    relevant = data.relevant_set(user_test_rows, movie_id_to_tmdb, pos_of)
    if not relevant:
        return None

    content_sim = data.content_similarity_to_profile(
        m["tfidf_norm"], user_train_rows, movie_id_to_tmdb, pos_of
    )
    user_vector = data.fold_in_user_vector(
        user_train_rows, movie_id_to_tmdb, pos_of,
        m["factors"], m["item_bias"], m["global_mean"], m["catalog_set"],
    )
    interaction = m["factors"] @ user_vector
    svd_raw = interaction + 0.15 * m["bias_norm"]

    return {
        "seen": seen,
        "relevant": relevant,
        "content_norm": normalize(content_sim),
        "svd_norm": normalize(svd_raw),
        "pop_norm": m["popularity_norm"].copy(),
    }


def rank_models(ua, alpha, pop_w, k):
    """Rank all models for one user given cached arrays. Returns dict of lists."""
    cn = ua["content_norm"]
    sn = ua["svd_norm"]
    pn = ua["pop_norm"]
    seen = ua["seen"]
    rankings = {}
    for model in MODEL_NAMES:
        if model == "popularity":
            base = pn
        elif model == "content":
            base = cn
        elif model == "svd":
            base = sn
        else:  # hybrid
            base = alpha * sn + (1.0 - alpha) * cn + pop_w * pn
        order = np.argsort(-base)
        rankings[model] = [int(i) for i in order if i in ua["seen_extra"] and i not in seen][:k]
    return rankings


def eligible_users(hist_by_user, test_by_user, min_train=3, max_users=None, seed=42):
    eligible = []
    for u in sorted(test_by_user):
        if u in hist_by_user and len(hist_by_user[u]) >= min_train:
            eligible.append(u)
    if max_users:
        rng = np.random.RandomState(seed)
        eligible = rng.choice(eligible, size=min(max_users, len(eligible)), replace=False).tolist()
    return eligible


def collect_user_arrays(eligible, hist_by_user, test_by_user, movie_id_to_tmdb, m):
    """Cache per-user score vectors so tuning can re-rank without recompute."""
    caches = {}
    catalog_set = set(m["catalog"].tolist())
    for u in eligible:
        ua = user_arrays(hist_by_user[u], test_by_user[u], movie_id_to_tmdb, m)
        if ua is not None:
            ua["seen_extra"] = catalog_set
            caches[u] = ua
    return caches


def evaluate_caches(caches, k=10, alpha=0.6, pop_w=0.0):
    """Rank every cached user for all models; returns per-user metrics +
    recommendation lists (no SVD/content recomputation)."""
    results = {model: {mm: [] for mm in RANKING_METRICS} for model in MODEL_NAMES}
    recommendations = {model: [] for model in MODEL_NAMES}
    for ua in caches.values():
        rankings = rank_models(ua, alpha, pop_w, k)
        for model in MODEL_NAMES:
            ranking = rankings[model]
            r = ua["relevant"]
            results[model]["precision"].append(metrics.precision_at_k(ranking, r, k))
            results[model]["recall"].append(metrics.recall_at_k(ranking, r, k))
            results[model]["ndcg"].append(metrics.ndcg_at_k(ranking, r, k))
            results[model]["hitrate"].append(metrics.hit_rate_at_k(ranking, r, k))
            recommendations[model].append(ranking)
    return results, recommendations


def summarize(results, recommendations, catalog_size, tfidf_norm, popularity_norm, config):
    out = {"config": config, "models": {}}
    for model in MODEL_NAMES:
        vals = results[model]
        recs = recommendations[model]
        out["models"][model] = {
            "precision": metrics.aggregate(vals["precision"]),
            "recall": metrics.aggregate(vals["recall"]),
            "ndcg": metrics.aggregate(vals["ndcg"]),
            "hitrate": metrics.aggregate(vals["hitrate"]),
            "coverage": metrics.catalog_coverage(recs, catalog_size),
            "diversity": metrics.intra_list_diversity(recs, tfidf_norm),
            "novelty": metrics.novelty(recs, popularity_norm),
            "_users": len(vals["ndcg"]),
        }
    out["config"]["evaluated_users"] = max(
        (out["models"][m]["_users"] for m in MODEL_NAMES), default=0
    )
    return out


def evaluate_split(train, val, test, movies, movie_id_to_tmdb, tmdb_order,
                   n_factors=50, k=10, alpha=0.6, pop_w=0.0, min_train=3,
                   max_users=None, seed=42, relevance_threshold=4.0):
    """Evaluate all models on test users whose history is train (+ val, which
    is chronological before test). Full-catalog, no negative sampling."""
    m = fit_models(train, val, movies, movie_id_to_tmdb, tmdb_order,
                   n_factors=n_factors, seed=seed)
    pos_of = m["pos_of"]

    combined = pd.concat([train, val]).sort_values(["userId", "timestamp"]) if len(val) else train
    hist_by_user = {u: g for u, g in combined.groupby("userId")}
    test_by_user = {u: g for u, g in test.groupby("userId")}

    eligible = eligible_users(hist_by_user, test_by_user, min_train=min_train,
                              max_users=max_users, seed=seed)
    caches = collect_user_arrays(eligible, hist_by_user, test_by_user, movie_id_to_tmdb, m)

    results, recommendations = evaluate_caches(caches, k=k, alpha=alpha, pop_w=pop_w)

    config = {
        "n_factors": n_factors, "k": k, "alpha": alpha, "pop_w": pop_w,
        "min_train": min_train, "max_users": max_users, "seed": seed,
        "relevance_threshold": relevance_threshold,
        "full_catalog": True, "negative_sampling": False,
        "protocol": "history=train+val, eval=test",
        "train_size": len(train), "val_size": len(val), "test_size": len(test),
        "eligible_users": len(eligible),
        "catalog_size": int(len(m["catalog"])),
    }
    out = summarize(results, recommendations, len(m["catalog"]),
                    m["tfidf_norm"], m["popularity_norm"], config)

    # rating prediction on held-out test ratings (SVD fold-in vs item-mean)
    svd_dots, svd_preds, base_preds = [], [], []
    item_mean = train.groupby("movieId")["rating"].mean()
    for u, test_rows in test_by_user.items():
        if u not in caches:
            continue
        hist = hist_by_user[u]
        uv = data.fold_in_user_vector(hist, movie_id_to_tmdb, pos_of,
                                      m["factors"], m["item_bias"], m["global_mean"],
                                      m["catalog_set"])
        for _, row in test_rows.iterrows():
            tmdb = movie_id_to_tmdb.get(row["movieId"])
            p = pos_of.get(tmdb)
            if p is None or p not in m["catalog_set"]:
                continue
            svd_preds.append(m["global_mean"] + m["item_bias"][p] + float(m["factors"][p] @ uv))
            base_preds.append(float(item_mean.get(row["movieId"], m["global_mean"])))
            svd_dots.append(row["rating"])

    if svd_dots:
        out["rating"] = {
            "n": len(svd_dots),
            "svd": {"rmse": metrics.rmse(svd_dots, svd_preds), "mae": metrics.mae(svd_dots, svd_preds)},
            "item_mean": {"rmse": metrics.rmse(svd_dots, base_preds), "mae": metrics.mae(svd_dots, base_preds)},
        }
    else:
        out["rating"] = {"n": 0}
    return out