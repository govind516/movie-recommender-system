"""Phase 1-7 — Leakage-safe evaluation on both protocols with tuned alpha.

Protocol A: random 80/10/10 split (secondary benchmark).
Protocol B: per-user temporal holdout, leave_last=1, val_last=1 (PRIMARY).

Models: popularity, content-only, SVD, hybrid(alpha*, pop_w*). Full-catalog
ranking, no negative sampling. Reports precision/recall/NDCG/HitRate plus
coverage, diversity, novelty, and rating prediction RMSE/MAE.

Usage:
    python scripts/eval_protocols.py [--k 10] [--users 300]
"""

import argparse

import recsys.data as data
import recsys.evaluate as ev
from recsys.run import load_all, save_report, load_report


def run_protocol(name, split_fn, movies_df, tmdb_order, ratings, movie_id_to_tmdb,
                 k, max_users, seed, tuned):
    if name == "random":
        train, val, test = split_fn(ratings)
        excluded = {}
    else:
        train, val, test, excluded = split_fn(ratings)

    alpha = tuned.get("alpha", 0.6)
    pop_w = tuned.get("pop_w", 0.0)
    result = ev.evaluate_split(
        train, val, test, movies_df, movie_id_to_tmdb, tmdb_order,
        k=k, alpha=alpha, pop_w=pop_w, max_users=max_users, seed=seed,
    )
    result["config"]["protocol"] = name
    result["config"]["excluded"] = excluded
    return result


def print_report(result, title):
    cfg = result["config"]
    print(f"\n{'=' * 62}")
    print(f"  {title}")
    print(f"  protocol={cfg['protocol']}  users={cfg['evaluated_users']}  "
          f"catalog={cfg['catalog_size']}  k={cfg['k']}  "
          f"alpha={cfg['alpha']}  pop_w={cfg['pop_w']}")
    print(f"  split sizes: train={cfg['train_size']} val={cfg['val_size']} test={cfg['test_size']}")
    print(f"  full-catalog ranking, no negative sampling")
    print(f"{'=' * 62}")
    print(f"  {'model':<12}{'P@K':>7}{'R@K':>7}{'NDCG@K':>8}{'HR@K':>7}"
          f"{'Cov':>7}{'Div':>7}{'Nov':>7}")
    for model, m in result["models"].items():
        print(f"  {model:<12}{m['precision']:>7.4f}{m['recall']:>7.4f}{m['ndcg']:>8.4f}"
              f"{m['hitrate']:>7.4f}{m['coverage']:>7.3f}{m['diversity']:>7.3f}{m['novelty']:>7.3f}")
    if result.get("rating", {}).get("n"):
        r = result["rating"]
        print(f"  rating prediction (n={r['n']}): "
              f"SVD RMSE={r['svd']['rmse']:.4f} MAE={r['svd']['mae']:.4f} | "
              f"item-mean RMSE={r['item_mean']['rmse']:.4f} MAE={r['item_mean']['mae']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--users", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-tuning", action="store_true",
                        help="use alpha=0.6, pop_w=0.0 instead of the tuned report")
    args = parser.parse_args()

    movies_df, tmdb_order, ratings, movie_id_to_tmdb, _ = load_all()

    if args.no_tuning:
        tuned = {"alpha": 0.6, "pop_w": 0.0}
    else:
        tuned = load_report("tune_hybrid_per-user-temporal.json")["best"]
        print(f"Using tuned hyperparameters: {tuned}")

    results = {}
    results["random"] = run_protocol(
        "random", lambda r: data.random_split(r, seed=args.seed),
        movies_df, tmdb_order, ratings, movie_id_to_tmdb, args.k, args.users, args.seed, tuned,
    )
    results["per-user-temporal"] = run_protocol(
        "per-user-temporal", lambda r: data.per_user_temporal_split(r, leave_last=1, val_last=1, min_history=5),
        movies_df, tmdb_order, ratings, movie_id_to_tmdb, args.k, args.users, args.seed, tuned,
    )

    print_report(results["random"], "Protocol A — Random split (secondary)")
    print_report(results["per-user-temporal"], "Protocol B — Per-user temporal holdout (PRIMARY)")

    for name, res in results.items():
        save_report(f"eval_{name}.json", res)


if __name__ == "__main__":
    main()