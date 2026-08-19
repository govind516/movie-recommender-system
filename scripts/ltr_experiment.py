"""Phase 9 — Learning-to-rank (LightGBM) experiment vs the tuned hybrid baseline.

Pipeline: candidate generation (content top-k + CF top-k + top popularity),
feature generation, LGBMRanker (lambdarank), evaluated on the exact same
per-user temporal protocol as the hybrid baseline.

The hybrid is the established baseline. LTR is adopted for ranking only if it
meaningfully improves NDCG@10/HitRate@10 without overfitting.

Usage:
    python -m scripts.ltr_experiment [--k 10]
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

import recsys.data as data
import recsys.evaluate as ev
import recsys.metrics as metrics
from recsys.run import load_all, save_report, load_report

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

NEIGHBORS = 20
POP_TOP = 200
LTR_TRAIN_FRAC, LTR_VAL_FRAC, EVAL_FRAC = 0.6, 0.2, 0.2
N_FEATURES = 17


def movie_year_lookup(movies_path):
    df = pd.read_csv(movies_path)
    id_col = "movie_id" if "movie_id" in df.columns else "id"
    df = df[[id_col, "release_date"]]
    years = {}
    for mid, date in zip(df[id_col], df["release_date"]):
        try:
            years[mid] = int(str(date)[:4])
        except (TypeError, ValueError):
            years[mid] = None
    return years


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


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


def build_tables(movies_df, m, train, movie_id_to_tmdb):
    """Metadata-only content neighbors + train-only CF neighbors + metadata."""
    n = len(movies_df)
    meta = {
        "genres": [set() for _ in range(n)],
        "keywords": [set() for _ in range(n)],
        "cast": [set() for _ in range(n)],
        "director": ["" for _ in range(n)],
        "year": np.zeros(n, dtype=np.int32),
        "vote_average": np.zeros(n),
        "vote_count": np.zeros(n),
        "popularity": np.zeros(n),
    }
    year_map = movie_year_lookup("data/tmdb_5000_movies.csv")
    for i, (_, row) in enumerate(movies_df.reset_index(drop=True).iterrows()):
        meta["genres"][i] = set(row["genres"])
        meta["keywords"][i] = set(row["keywords"])
        meta["cast"][i] = set(row["cast"])
        meta["director"][i] = row["crew"][0] if row["crew"] else ""
        meta["year"][i] = year_map.get(row["movie_id"], 0) or 0
        meta["vote_average"][i] = float(row["vote_average"] or 0)
        meta["vote_count"][i] = float(row["vote_count"] or 0)
        meta["popularity"][i] = float(row["popularity"] or 0)

    tfidf_norm, _ = data.content_vectors(movies_df)
    tfidf_dense = np.asarray(tfidf_norm.todense(), dtype=np.float32)
    content_sim = cosine_similarity(tfidf_dense)
    content_idx, content_sco = top_k_from_similarity(content_sim, NEIGHBORS)
    del content_sim

    catalog = m["catalog"]
    latent = m["factors"][catalog]
    cf_sim = cosine_similarity(latent)
    sub_idx, sub_sco = top_k_from_similarity(cf_sim, NEIGHBORS)
    cf_idx = np.full((n, NEIGHBORS), -1, dtype=np.int64)
    cf_scores = np.zeros((n, NEIGHBORS), dtype=np.float32)
    for local, gpos in enumerate(catalog):
        keep = sub_idx[local]
        keep = keep[keep >= 0]
        if len(keep):
            cf_idx[gpos, : len(keep)] = catalog[keep]
            cf_scores[gpos, : len(keep)] = sub_sco[local, : len(keep)]

    return meta, tfidf_dense, content_idx, cf_idx


def candidate_pool(ua, content_idx, cf_idx, catalog_set, pop_top_positions):
    seen = ua["seen"]
    cand = set(pop_top_positions)
    for p in seen:
        cand.update(int(x) for x in content_idx[p] if x >= 0)
        cand.update(int(x) for x in cf_idx[p] if x >= 0)
    return {c for c in cand if c in catalog_set and c not in seen}


def user_meta_profile(ua, meta):
    genres, keywords, cast, directors = set(), set(), set(), set()
    for p in ua["seen"]:
        genres |= meta["genres"][p]
        keywords |= meta["keywords"][p]
        cast |= meta["cast"][p]
        if meta["director"][p]:
            directors.add(meta["director"][p])
    return genres, keywords, cast, directors


def build_features_for_user(u, ua, pool, meta, tfidf_dense, m, train_rating_stats,
                            movie_id_to_tmdb, pos_of, history_rows):
    """Feature matrix for one user's candidate pool (order matches pool)."""
    pool = sorted(pool)
    rated = [p for p in ua["seen"]]
    genres, keywords, cast, directors = user_meta_profile(ua, meta)
    mean_rating = float(np.mean([r[1]["rating"] for r in history_rows])) if history_rows else 0.0
    X = np.zeros((len(pool), N_FEATURES), dtype=np.float64)

    R = np.array(rated, dtype=int)
    P = np.array(pool, dtype=int)
    content_sim_block = tfidf_dense[P] @ tfidf_dense[R].T if len(R) else None
    cf_sim_block = m["factors"][P] @ m["factors"][R].T if len(R) else None

    for j, p in enumerate(pool):
        X[j, 0] = ua["content_norm"][p]
        X[j, 1] = ua["svd_raw"][p]
        X[j, 2] = ua["svd_pred"][p]
        X[j, 3] = meta["popularity"][p]
        X[j, 4] = meta["vote_average"][p]
        X[j, 5] = meta["vote_count"][p]
        X[j, 6] = meta["year"][p]
        X[j, 7] = jaccard(genres, meta["genres"][p])
        X[j, 8] = jaccard(keywords, meta["keywords"][p])
        X[j, 9] = jaccard(cast, meta["cast"][p])
        X[j, 10] = 1.0 if meta["director"][p] and meta["director"][p] in directors else 0.0
        X[j, 11] = float(len(rated))
        X[j, 12] = mean_rating
        X[j, 13] = float(train_rating_stats["count"].get(p, 0))
        X[j, 14] = float(train_rating_stats["mean"].get(p, 0.0))
        X[j, 15] = float(content_sim_block[j].max()) if content_sim_block is not None else 0.0
        X[j, 16] = float(cf_sim_block[j].max()) if cf_sim_block is not None else 0.0
    return X, pool


def build_dataset(users, caches, history_by_user, label_map, meta, tfidf_dense, m,
                  content_idx, cf_idx, pop_top_positions, train_rating_stats,
                  movie_id_to_tmdb, pos_of):
    X_all, y_all, groups, out = [], [], [], []
    for u in users:
        ua = caches.get(u)
        if ua is None:
            continue
        pool = candidate_pool(ua, content_idx, cf_idx, m["catalog_set"], pop_top_positions)
        labels = label_map.get(u, set())
        if not pool or not (labels & set(pool)):
            continue
        history_rows = list(history_by_user[u].iterrows())
        X, pool = build_features_for_user(u, ua, pool, meta, tfidf_dense, m,
                                          train_rating_stats, movie_id_to_tmdb,
                                          pos_of, history_rows)
        y = np.array([1.0 if p in labels else 0.0 for p in pool])
        X_all.append(X)
        y_all.append(y)
        groups.append(len(pool))
        out.append((u, pool, ua, labels & set(pool)))
    return (np.vstack(X_all) if X_all else np.zeros((0, N_FEATURES)),
            np.concatenate(y_all) if y_all else np.zeros(0),
            np.array(groups, dtype=int), out)


def pool_metrics(out, score_fn, k):
    prec, rec, ndcg, hr = [], [], [], []
    for u, pool, ua, labels in out:
        order = score_fn(u, pool, ua)
        ranking = [pool[i] for i in order[:k]]
        prec.append(metrics.precision_at_k(ranking, labels, k))
        rec.append(metrics.recall_at_k(ranking, labels, k))
        ndcg.append(metrics.ndcg_at_k(ranking, labels, k))
        hr.append(metrics.hit_rate_at_k(ranking, labels, k))
    return {name: metrics.aggregate(v) if v else 0.0
            for name, v in zip(("precision", "recall", "ndcg", "hitrate"),
                               (prec, rec, ndcg, hr))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not HAS_LGB:
        print("lightgbm not installed. Install with: pip install lightgbm")
        return

    movies_df, tmdb_order, ratings, movie_id_to_tmdb, _ = load_all()
    tuned = load_report("tune_hybrid_per-user-temporal.json")["best"]
    alpha, pop_w = tuned["alpha"], tuned["pop_w"]

    train, val, test, excluded = data.per_user_temporal_split(
        ratings, leave_last=1, val_last=1, min_history=5)
    print("Temporal split exclusion:", excluded)

    m = ev.fit_models(train, val, movies_df, movie_id_to_tmdb, tmdb_order)
    meta, tfidf_dense, content_idx, cf_idx = build_tables(movies_df, m, train, movie_id_to_tmdb)
    pos_of = m["pos_of"]

    pop_top_positions = [p for p in np.argsort(-m["popularity_norm"]) if p in m["catalog_set"]][:POP_TOP]

    train_stats = {
        "count": train.groupby(train["movieId"].map(movie_id_to_tmdb).map(pos_of)).size().to_dict(),
        "mean": train.groupby(train["movieId"].map(movie_id_to_tmdb).map(pos_of)).rating.mean().to_dict(),
    }

    users = sorted(train["userId"].unique())
    rng = np.random.RandomState(args.seed)
    rng.shuffle(users)
    n_lt = int(len(users) * LTR_TRAIN_FRAC)
    n_lv = int(len(users) * LTR_VAL_FRAC)
    ltr_train_users, ltr_val_users, eval_users = users[:n_lt], users[n_lt:n_lt + n_lv], users[n_lt + n_lv:]

    hist_by_user = {u: g for u, g in train.groupby("userId")}
    val_by_user = {u: g for u, g in val.groupby("userId")}
    val_labels = {u: {pos_of[movie_id_to_tmdb[r["movieId"]]] for _, r in g.iterrows()
                      if movie_id_to_tmdb[r["movieId"]] in pos_of}
                  for u, g in val.groupby("userId")}

    caches = ev.collect_user_arrays(users, hist_by_user, val_by_user, movie_id_to_tmdb, m)
    for u, ua in caches.items():
        uv = data.fold_in_user_vector(hist_by_user[u], movie_id_to_tmdb, pos_of,
                                      m["factors"], m["item_bias"], m["global_mean"], m["catalog_set"])
        raw = m["factors"] @ uv
        ua["svd_raw"] = raw
        ua["svd_pred"] = m["global_mean"] + m["item_bias"] + raw

    Xtr, ytr, gtr, tr_out = build_dataset(
        ltr_train_users, caches, hist_by_user, val_labels, meta, tfidf_dense, m,
        content_idx, cf_idx, pop_top_positions, train_stats, movie_id_to_tmdb, pos_of)
    Xva, yva, gva, va_out = build_dataset(
        ltr_val_users, caches, hist_by_user, val_labels, meta, tfidf_dense, m,
        content_idx, cf_idx, pop_top_positions, train_stats, movie_id_to_tmdb, pos_of)
    print(f"LTR train: {len(tr_out)} groups, {len(Xtr)} rows, pos-rate={ytr.mean():.4f}")
    print(f"LTR val  : {len(va_out)} groups, {len(Xva)} rows, pos-rate={yva.mean():.4f}")

    model = lgb.LGBMRanker(objective="lambdarank", metric="ndcg", boosting_type="gbdt",
                           n_estimators=200, learning_rate=0.05, num_leaves=31, seed=args.seed)
    model.fit(Xtr, ytr, group=gtr, eval_set=[(Xva, yva)], eval_group=[gva],
              eval_metric="ndcg", callbacks=[lgb.early_stopping(20, verbose=False)])
    print(f"Best iteration: {model.best_iteration_}")

    # ---- Final evaluation: eval_users, history=train+val, labels=test ----
    combined = pd.concat([train, val]).sort_values(["userId", "timestamp"])
    hist_eval = {u: g for u, g in combined.groupby("userId")}
    test_by_user = {u: g for u, g in test.groupby("userId")}
    test_labels = {u: {pos_of[movie_id_to_tmdb[r["movieId"]]] for _, r in g.iterrows()
                       if movie_id_to_tmdb[r["movieId"]] in pos_of}
                   for u, g in test.groupby("userId")}

    caches_eval = ev.collect_user_arrays(eval_users, hist_eval, test_by_user, movie_id_to_tmdb, m)
    for u, ua in caches_eval.items():
        uv = data.fold_in_user_vector(hist_eval[u], movie_id_to_tmdb, pos_of,
                                      m["factors"], m["item_bias"], m["global_mean"], m["catalog_set"])
        raw = m["factors"] @ uv
        ua["svd_raw"] = raw
        ua["svd_pred"] = m["global_mean"] + m["item_bias"] + raw

    Xte, yte, gte, te_out = build_dataset(
        eval_users, caches_eval, hist_eval, test_labels, meta, tfidf_dense, m,
        content_idx, cf_idx, pop_top_positions, train_stats, movie_id_to_tmdb, pos_of)
    ltr_scores = model.predict(Xte)

    # group-sliced LTR ranking (order matches te_out)
    ltr_orders = []
    start = 0
    for g in gte:
        ltr_orders.append(np.argsort(-ltr_scores[start:start + g]))
        start += g
    ltr_order_by_user = {u: ltr_orders[i] for i, (u, _, _, _) in enumerate(te_out)}

    def hybrid_pool_score(u, pool, ua):
        cn, sn, pn = ua["content_norm"], ua["svd_norm"], ua["pop_norm"]
        base = alpha * sn + (1 - alpha) * cn + pop_w * pn
        return np.argsort(-base[list(pool)])

    res_full, _ = ev.evaluate_caches(caches_eval, k=args.k, alpha=alpha, pop_w=pop_w)
    hybrid_full = {k: metrics.aggregate(res_full["hybrid"][k]) for k in
                   ("precision", "recall", "ndcg", "hitrate")}
    hybrid_pool = pool_metrics(te_out, hybrid_pool_score, args.k)
    ltr_pool = pool_metrics(te_out, lambda u, pool, ua: ltr_order_by_user[u], args.k)

    pool_recall = sum(1 for _, _, _, labels in te_out if labels) / max(1, len(eval_users))

    print("\n" + "=" * 70)
    print(f"  Final evaluation ({len(te_out)} users with test item in candidate pool; "
          f"pool recall = {pool_recall:.3f} of {len(eval_users)} eval users)")
    print("=" * 70)
    print(f"  {'model':<24}{'P@10':>7}{'R@10':>7}{'NDCG@10':>8}{'HR@10':>7}")
    for name, d in [("hybrid (full catalog)", hybrid_full),
                    ("hybrid (pool-restricted)", hybrid_pool),
                    ("LTR (pool-restricted)", ltr_pool)]:
        print(f"  {name:<24}{d['precision']:>7.4f}{d['recall']:>7.4f}{d['ndcg']:>8.4f}{d['hitrate']:>7.4f}")

    report = {
        "k": args.k, "seed": args.seed, "alpha": alpha, "pop_w": pop_w,
        "ltr_train_groups": len(tr_out), "ltr_val_groups": len(va_out),
        "final_users": len(te_out), "pool_recall": pool_recall,
        "best_iteration": int(model.best_iteration_),
        "models": {"hybrid_full": hybrid_full, "hybrid_pool": hybrid_pool, "ltr_pool": ltr_pool},
    }
    save_report("ltr_experiment.json", report)


if __name__ == "__main__":
    main()