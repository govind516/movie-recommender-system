"""Phase 8 — Measured cold-start behavior by user history-size buckets.

Leave-one-out protocol: for every user, the latest rating is the test item and
everything earlier is the (leakage-free) training history. SVD is fit on the
leave-one-out training set only. Buckets are defined by the size of the user's
training history; buckets with too few users are not reported.

Models compared per bucket: hybrid (tuned alpha), content-only, popularity.

Usage:
    python scripts/cold_start.py [--k 10]
"""

import argparse

import numpy as np

import recsys.data as data
import recsys.evaluate as ev
import recsys.metrics as metrics
from recsys.run import load_all, save_report, load_report

BUCKETS = [("1", 1, 1), ("2-3", 2, 3), ("4-5", 4, 5),
           ("6-10", 6, 10), ("11-20", 11, 20), ("21+", 21, 10**9)]
MIN_BUCKET_USERS = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    movies_df, tmdb_order, ratings, movie_id_to_tmdb, _ = load_all()
    tuned = load_report("tune_hybrid_per-user-temporal.json")["best"]
    alpha, pop_w = tuned["alpha"], tuned["pop_w"]

    # Leave-one-out: latest rating per user is test; rest is leakage-free train.
    sorted_ratings = ratings.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    test_idx = sorted_ratings.groupby("userId").tail(1).index
    test = sorted_ratings.loc[test_idx]
    train = sorted_ratings.drop(test_idx)

    m = ev.fit_models(train, test, movies_df, movie_id_to_tmdb, tmdb_order)
    pos_of = m["pos_of"]
    hist_by_user = {u: g for u, g in train.groupby("userId")}
    test_by_user = {u: g for u, g in test.groupby("userId")}

    print(f"Leave-one-out split: train={len(train)} test={len(test)}, "
          f"catalog={len(m['catalog'])}, tuned alpha={alpha}, pop_w={pop_w}")

    per_bucket = {model: [] for model in ev.MODEL_NAMES}
    bucket_sizes = []
    rows = []
    for label, lo, hi in BUCKETS:
        users = [u for u, g in hist_by_user.items() if lo <= len(g) <= hi]
        if len(users) < MIN_BUCKET_USERS:
            print(f"\nBucket '{label}': {len(users)} users — below {MIN_BUCKET_USERS}, skipped")
            continue
        caches = ev.collect_user_arrays(users, hist_by_user, test_by_user, movie_id_to_tmdb, m)
        results, _ = ev.evaluate_caches(caches, k=args.k, alpha=alpha, pop_w=pop_w)
        n = len(caches)
        row = {"bucket": label, "users": n,
               "min_history": lo, "max_history": hi}
        for model in ev.MODEL_NAMES:
            row[f"{model}_hitrate"] = metrics.aggregate(results[model]["hitrate"])
            row[f"{model}_ndcg"] = metrics.aggregate(results[model]["ndcg"])
            row[f"{model}_recall"] = metrics.aggregate(results[model]["recall"])
        rows.append(row)
        bucket_sizes.append(n)
        print(f"\nBucket '{label}' ({n} users, history {lo}-{hi}):")
        print(f"  {'model':<12}{'HR@10':>8}{'NDCG@10':>8}{'R@10':>8}")
        for model in ev.MODEL_NAMES:
            print(f"  {model:<12}{row[f'{model}_hitrate']:>8.4f}"
                  f"{row[f'{model}_ndcg']:>8.4f}{row[f'{model}_recall']:>8.4f}")

    report = {"k": args.k, "alpha": alpha, "pop_w": pop_w,
              "buckets": rows, "min_bucket_users": MIN_BUCKET_USERS}
    save_report("cold_start.json", report)


if __name__ == "__main__":
    main()