"""Ablation experiments (recommendation item 6).

  1. Porter stemming vs. no stemming        (content-only NDCG@10/R@10/HR@10)
  2. SVD factors 20 / 50 / 100              (SVD + hybrid ranking metrics)
  3. Hybrid alpha default                   (from the validation tuning report)

Runs on the leave-one-out protocol (latest rating per user = test; SVD fit on
the rest). Keeps the rejected LTR/SBERT experiments untouched.

Usage:
    python -m scripts.ablation_experiments [--k 10]
"""

import argparse

import numpy as np

import build_data
import recsys.data as data
import recsys.evaluate as ev
import recsys.metrics as metrics
from recsys.run import load_all, save_report, load_report

FACTOR_COUNTS = (20, 50, 100)


class IdentityStemmer:
    def stem(self, word):
        return word


def content_only_metrics(embeddings, users, hist_by_user, test_by_user, label_map,
                         movie_id_to_tmdb, pos_of, catalog_set, k):
    prec, rec, ndcg, hr = [], [], [], []
    for u in users:
        hist = hist_by_user.get(u)
        if hist is None or len(hist) == 0:
            continue
        prof = np.zeros(embeddings.shape[1], dtype=np.float32)
        for _, r in hist.iterrows():
            tmdb = movie_id_to_tmdb.get(r["movieId"])
            p = pos_of.get(tmdb)
            if p is not None:
                prof += (r["rating"] - 3.0) * embeddings[p]
        sims = embeddings @ prof
        labels = label_map.get(u, set())
        relevant = labels & catalog_set
        if not relevant:
            continue
        seen = {pos_of[movie_id_to_tmdb[r["movieId"]]] for _, r in hist.iterrows()
                if movie_id_to_tmdb[r["movieId"]] in pos_of}
        ranking = [p for p in np.argsort(-sims) if p in catalog_set and p not in seen][:k]
        prec.append(metrics.precision_at_k(ranking, relevant, k))
        rec.append(metrics.recall_at_k(ranking, relevant, k))
        ndcg.append(metrics.ndcg_at_k(ranking, relevant, k))
        hr.append(metrics.hit_rate_at_k(ranking, relevant, k))
    return {name: metrics.aggregate(v) if v else 0.0
            for name, v in zip(("precision", "recall", "ndcg", "hitrate"),
                               (prec, rec, ndcg, hr))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    movies_df, tmdb_order, ratings, movie_id_to_tmdb, _ = load_all()
    pos_of = data.pos_by_tmdb(tmdb_order)

    # Leave-one-out split
    sorted_ratings = ratings.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    test_idx = sorted_ratings.groupby("userId").tail(1).index
    test = sorted_ratings.loc[test_idx]
    train = sorted_ratings.drop(test_idx)
    hist_by_user = {u: g for u, g in train.groupby("userId")}
    test_by_user = {u: g for u, g in test.groupby("userId")}
    label_map = {u: {pos_of[movie_id_to_tmdb[r["movieId"]]] for _, r in g.iterrows()
                     if movie_id_to_tmdb[r["movieId"]] in pos_of}
                 for u, g in test.groupby("userId")}
    users = [u for u in sorted(test["userId"].unique())
             if u in hist_by_user and len(hist_by_user[u]) > 0]

    m = ev.fit_models(train, test, movies_df, movie_id_to_tmdb, tmdb_order)
    catalog_set = set(m["catalog"].tolist())

    report = {"k": args.k}

    # ---- 1. Stemming on/off (content-only) ----
    print("\n=== 1. Porter stemming vs. no stemming (content-only) ===")
    stem_results = {}
    for label, stemmer in (("stemmed", build_data.PorterStemmer()),
                           ("unstemmed", IdentityStemmer())):
        alt = build_data.load_tmdb("data/tmdb_5000_movies.csv",
                                   "data/tmdb_5000_credits.csv", stemmer)
        alt = alt.loc[alt["movie_id"].isin(set(tmdb_order))].reset_index(drop=True)
        alt_order = alt["movie_id"].tolist()
        tfidf_norm, _ = data.content_vectors(alt)
        dense = np.asarray(tfidf_norm.todense(), dtype=np.float32)
        alt_pos = data.pos_by_tmdb(alt_order)
        res = content_only_metrics(dense, users, hist_by_user, test_by_user, label_map,
                                   movie_id_to_tmdb, alt_pos, catalog_set, args.k)
        stem_results[label] = res
        print(f"  {label:<12}{res['ndcg']:>9.4f}  recall@10={res['recall']:.4f}  "
              f"hitrate@10={res['hitrate']:.4f}")
    report["stemming"] = stem_results

    # ---- 2. SVD factors 20 / 50 / 100 ----
    print("\n=== 2. SVD factors 20 / 50 / 100 (leave-one-out, full catalog) ===")
    factors_results = {}
    print(f"  {'factors':>8}{'model':<8}{'P@10':>7}{'R@10':>7}{'NDCG@10':>8}{'HR@10':>7}")
    for nf in FACTOR_COUNTS:
        res = ev.evaluate_split(train, test.iloc[0:0], test, movies_df, movie_id_to_tmdb,
                                tmdb_order, n_factors=nf, k=args.k, max_users=400)
        factors_results[nf] = {model: {k: v for k, v in md.items() if k in
                                       ("precision", "recall", "ndcg", "hitrate")}
                               for model, md in res["models"].items()}
        for model in ev.MODEL_NAMES:
            d = factors_results[nf][model]
            print(f"  {nf:>8}{model:<8}{d['precision']:>7.4f}{d['recall']:>7.4f}"
                  f"{d['ndcg']:>8.4f}{d['hitrate']:>7.4f}")
    report["svd_factors"] = factors_results

    # ---- 3. Hybrid alpha default from validation tuning ----
    print("\n=== 3. Hybrid alpha default (from validation tuning) ===")
    tuning = load_report("tune_hybrid_per-user-temporal.json")
    best = tuning["best"]
    print(f"  Best validation config: alpha={best['alpha']}, pop_w={best['pop_w']}, "
          f"NDCG@10={best['ndcg']:.4f}")
    top5 = sorted(tuning["grid"], key=lambda r: -r["ndcg"])[:5]
    print("  Top-5 configs:")
    for row in top5:
        print(f"    alpha={row['alpha']:.1f} pop_w={row['pop_w']:.1f} "
              f"NDCG@10={row['ndcg']:.4f} HR@10={row['hitrate']:.4f}")
    report["alpha_default"] = {"best": best, "top5": top5}

    save_report("ablation_experiments.json", report)
    print("\nSaved report: reports/ablation_experiments.json")


if __name__ == "__main__":
    main()