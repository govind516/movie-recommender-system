"""Ranking, accuracy, and quality metrics."""

import numpy as np

EPS = 1e-9


def dcg_at_k(hits, k):
    return sum(h / np.log2(i + 2) for i, h in enumerate(hits[:k]))


def idcg_at_k(relevant_count, k):
    return sum(1.0 / np.log2(i + 2) for i in range(min(relevant_count, k)))


def precision_at_k(ranking, relevant, k):
    hits = sum(1 for i in ranking[:k] if i in relevant)
    return hits / k if k else 0.0


def recall_at_k(ranking, relevant, k):
    hits = sum(1 for i in ranking[:k] if i in relevant)
    return hits / len(relevant) if relevant else 0.0


def ndcg_at_k(ranking, relevant, k):
    hits = [1 if i in relevant else 0 for i in ranking[:k]]
    ideal = idcg_at_k(len(relevant), k)
    return dcg_at_k(hits, k) / ideal if ideal else 0.0


def hit_rate_at_k(ranking, relevant, k):
    return 1.0 if any(i in relevant for i in ranking[:k]) else 0.0


def rmse(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    return float(np.sqrt(np.mean((predicted - actual) ** 2))) if len(actual) else 0.0


def mae(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    return float(np.mean(np.abs(predicted - actual))) if len(actual) else 0.0


def catalog_coverage(recommendations, catalog_size):
    """Fraction of the eligible catalog that appears in any recommendation."""
    seen = set()
    for rec in recommendations:
        seen.update(rec)
    return len(seen) / catalog_size if catalog_size else 0.0


def intra_list_diversity(recommendations, tfidf_norm):
    """Mean over users of mean pairwise 1 - cosine_sim within a list.

    Pairwise similarities are computed on the fly from the normalized TF-IDF
    vectors (metadata-only) so no full similarity matrix is needed.
    """
    import scipy.sparse as sp

    values = []
    for rec in recommendations:
        if len(rec) < 2:
            continue
        sub = sp.csr_matrix(tfidf_norm[rec])
        sim = (sub @ sub.T).toarray()
        tri = sim[np.triu_indices(len(rec), k=1)]
        values.append(float(np.mean(1.0 - tri)) if len(tri) else 0.0)
    return float(np.mean(values)) if values else 0.0


def novelty(recommendations, popularity_norm):
    """Mean over users of mean (1 - popularity) of recommended items.
    Higher = recommends less-popular (more novel) movies."""
    values = []
    for rec in recommendations:
        if not rec:
            continue
        values.append(float(np.mean(1.0 - popularity_norm[rec])))
    return float(np.mean(values)) if values else 0.0


def aggregate(metric_values):
    """Mean of per-user metric lists; returns 0.0 if empty."""
    return float(np.mean(metric_values)) if metric_values else 0.0