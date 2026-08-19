"""Phase 3 & 4 — Three-way split + tune hybrid alpha and popularity weight.

Grid-searches alpha in [0.0 .. 1.0] step 0.1 and popularity weight in
{0.0, 0.1, 0.2, 0.3} on the VALIDATION split (test set untouched). Per-user
score vectors are computed once and re-ranked for every configuration.

Usage:
    python scripts/tune_hybrid.py [--split random|temporal] [--k 10] [--users 300]
"""

import argparse
import sys

import numpy as np

import recsys.data as data
import recsys.evaluate as ev
import recsys.metrics as metrics
from recsys.run import load_all, save_report

ALPHAS = [round(a * 0.1, 1) for a in range(0, 11)]
POP_WS = [0.0, 0.1, 0.2, 0.3]
METRIC = "ndcg"


def tune(split, k, max_users, seed):
    movies_df, tmdb_order, ratings, movie_id_to_tmdb, _ = load_all()

    if split == "random":
        train, val, test = data.random_split(ratings, seed=seed)
        protocol = "random"
    else:
        train, val, test, excluded = data.per_user_temporal_split(
            ratings, leave_last=1, val_last=1, min_history=5
        )
        protocol = "per-user-temporal"
        print("Per-user temporal split exclusion:", excluded)

    m = ev.fit_models(train, val, movies_df, movie_id_to_tmdb, tmdb_order, seed=seed)

    # Validation users: history = train, labels = val (test set untouched).
    hist_by_user = {u: g for u, g in train.groupby("userId")}
    val_by_user = {u: g for u, g in val.groupby("userId")}
    eligible = ev.eligible_users(hist_by_user, val_by_user, min_train=3,
                                 max_users=max_users, seed=seed)
    caches = ev.collect_user_arrays(eligible, hist_by_user, val_by_user, movie_id_to_tmdb, m)

    print(f"\nTuning on {len(caches)} validation users (catalog={len(m['catalog'])}), metric={METRIC}@10")
    print(f"{'alpha':>6}{'pop_w':>6}  {'P@10':>7}{'R@10':>7}{'NDCG@10':>8}{'HR@10':>7}")

    best = None
    rows = []
    for alpha in ALPHAS:
        for pop_w in POP_WS:
            results, _ = ev.evaluate_caches(caches, k=k, alpha=alpha, pop_w=pop_w)
            mean_ndcg = metrics.aggregate(results["hybrid"]["ndcg"])
            row = {
                "alpha": alpha, "pop_w": pop_w,
                "precision": metrics.aggregate(results["hybrid"]["precision"]),
                "recall": metrics.aggregate(results["hybrid"]["recall"]),
                "ndcg": mean_ndcg,
                "hitrate": metrics.aggregate(results["hybrid"]["hitrate"]),
            }
            rows.append(row)
            print(f"{alpha:>6.1f}{pop_w:>6.1f}  {row['precision']:>7.4f}{row['recall']:>7.4f}"
                  f"{row['ndcg']:>8.4f}{row['hitrate']:>7.4f}")
            if best is None or mean_ndcg > best["ndcg"]:
                best = row

    report = {
        "protocol": protocol, "k": k, "seed": seed, "val_users": len(caches),
        "catalog_size": int(len(m["catalog"])),
        "best": best, "grid": rows,
    }
    save_report(f"tune_hybrid_{protocol}.json", report)
    print(f"\nBest: alpha={best['alpha']}, pop_w={best['pop_w']}, {METRIC}@10={best['ndcg']:.4f}")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["random", "temporal"], default="temporal")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--users", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tune(args.split, args.k, args.users or None, args.seed)


if __name__ == "__main__":
    main()