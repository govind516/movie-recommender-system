"""Phase 10 — Semantic content experiment: sentence embeddings vs TF-IDF.

Compares content-only recommendation quality of:
  * TF-IDF (baseline, currently used in production)
  * Sentence-transformers embeddings (candidate)

on the exact same leave-one-out protocol as the cold-start analysis (SVD not
involved; both models are metadata-only). Same text source (movie "tags").
Integrate embeddings only if they materially improve quality; otherwise retain
the simpler, lighter TF-IDF.

Usage:
    python -m scripts.semantic_experiment [--k 10] [--model all-MiniLM-L6-v2]
"""

import argparse
import os

import numpy as np
import pandas as pd

import recsys.data as data
import recsys.evaluate as ev
import recsys.metrics as metrics
from recsys.run import load_all, save_report

try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except ImportError:
    HAS_SBERT = False


def embed_texts(texts, model_name, cache_path):
    if os.path.exists(cache_path):
        print(f"Loading cached embeddings from {cache_path}")
        return np.load(cache_path)
    print(f"Embedding {len(texts)} documents with {model_name} ...")
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=64, show_progress_bar=False,
                       normalize_embeddings=True)
    np.save(cache_path, emb)
    return emb


def content_profile(embeddings, rows, movie_id_to_tmdb, pos_of, center=3.0):
    profile = np.zeros(embeddings.shape[1], dtype=np.float32)
    for _, r in rows.iterrows():
        tmdb = movie_id_to_tmdb.get(r["movieId"])
        p = pos_of.get(tmdb)
        if p is not None:
            profile += (r["rating"] - center) * embeddings[p]
    return profile


def evaluate_content(users, hist_by_user, test_by_user, embeddings, label_map,
                     movie_id_to_tmdb, pos_of, catalog_set, k):
    prec, rec, ndcg, hr = [], [], [], []
    for u in users:
        hist = hist_by_user.get(u)
        if hist is None or len(hist) == 0:
            continue
        prof = content_profile(embeddings, hist, movie_id_to_tmdb, pos_of)
        sims = embeddings @ prof
        labels = label_map.get(u, set())
        if not (labels & catalog_set):
            continue
        seen = {pos_of[movie_id_to_tmdb[r["movieId"]]] for _, r in hist.iterrows()
                if movie_id_to_tmdb[r["movieId"]] in pos_of}
        cands = [p for p in np.argsort(-sims) if p in catalog_set and p not in seen]
        ranking = cands[:k]
        relevant = labels & catalog_set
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
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    if not HAS_SBERT:
        print("sentence-transformers not installed. Install with: pip install sentence-transformers")
        return

    movies_df, tmdb_order, ratings, movie_id_to_tmdb, _ = load_all()
    pos_of = data.pos_by_tmdb(tmdb_order)

    # Leave-one-out (same as cold-start): latest rating = test, rest = train.
    sorted_ratings = ratings.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    test_idx = sorted_ratings.groupby("userId").tail(1).index
    test = sorted_ratings.loc[test_idx]
    train = sorted_ratings.drop(test_idx)
    hist_by_user = {u: g for u, g in train.groupby("userId")}
    test_by_user = {u: g for u, g in test.groupby("userId")}

    # Catalog = movies with training ratings (SVD-equivalent universe).
    m = ev.fit_models(train, test, movies_df, movie_id_to_tmdb, tmdb_order)
    catalog_set = set(m["catalog"].tolist())
    users = sorted(test["userId"].unique())
    users = [u for u in users if u in hist_by_user and len(hist_by_user[u]) > 0]

    label_map = {u: {pos_of[movie_id_to_tmdb[r["movieId"]]] for _, r in g.iterrows()
                     if movie_id_to_tmdb[r["movieId"]] in pos_of}
                 for u, g in test.groupby("userId")}

    # TF-IDF embeddings (metadata-only)
    tfidf_norm, _ = data.content_vectors(movies_df)
    tfidf_dense = np.asarray(tfidf_norm.todense(), dtype=np.float32)

    # SBERT embeddings (cached)
    sbert_emb = embed_texts(movies_df["tags"].tolist(), args.model,
                            f"reports/embeddings_{args.model.replace('/','_')}.npy")
    sbert_emb_overview = embed_texts(
        movies_df["overview"].apply(lambda words: " ".join(words)).tolist(), args.model,
        f"reports/embeddings_{args.model.replace('/','_')}_overview.npy")

    res_tfidf = evaluate_content(users, hist_by_user, test_by_user, tfidf_dense,
                                 label_map, movie_id_to_tmdb, pos_of, catalog_set, args.k)
    res_sbert = evaluate_content(users, hist_by_user, test_by_user, sbert_emb,
                                 label_map, movie_id_to_tmdb, pos_of, catalog_set, args.k)
    res_sbert_ov = evaluate_content(users, hist_by_user, test_by_user, sbert_emb_overview,
                                    label_map, movie_id_to_tmdb, pos_of, catalog_set, args.k)

    print("\n" + "=" * 60)
    print(f"  Content-only models, leave-one-out, {len(users)} users, catalog={len(catalog_set)}")
    print("=" * 60)
    print(f"  {'model':<28}{'P@10':>7}{'R@10':>7}{'NDCG@10':>8}{'HR@10':>7}")
    print(f"  {'TF-IDF (baseline)':<28}{res_tfidf['precision']:>7.4f}{res_tfidf['recall']:>7.4f}"
          f"{res_tfidf['ndcg']:>8.4f}{res_tfidf['hitrate']:>7.4f}")
    print(f"  {f'SBERT {args.model} (tags)':<28}{res_sbert['precision']:>7.4f}{res_sbert['recall']:>7.4f}"
          f"{res_sbert['ndcg']:>8.4f}{res_sbert['hitrate']:>7.4f}")
    print(f"  {f'SBERT {args.model} (overview)':<28}{res_sbert_ov['precision']:>7.4f}{res_sbert_ov['recall']:>7.4f}"
          f"{res_sbert_ov['ndcg']:>8.4f}{res_sbert_ov['hitrate']:>7.4f}")

    report = {"k": args.k, "model": args.model, "users": len(users),
              "catalog_size": int(len(catalog_set)),
              "tfidf": res_tfidf, "sbert_tags": res_sbert, "sbert_overview": res_sbert_ov}
    save_report("semantic_experiment.json", report)


if __name__ == "__main__":
    main()