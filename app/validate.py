"""Artifact validation for the production recommender artifacts.

Run before the app loads .pkl files (startup) and in CI. Checks:

  - schema / dimensions are consistent across all four artifacts
  - top-K neighbor indices are valid and scores are finite
  - SVD factor count matches the expected model config
  - no NaN/Inf in any numeric artifact
  - the metadata manifest (metadata.json) is present and consistent

Returns the list of errors found; raises nothing by default so callers can
decide how to surface problems.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACTS_DIR = Path(os.environ.get("MOVIE_ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts"))
REQUIRED_MOVIE_COLUMNS = (
    "movie_id",
    "title",
    "overview",
    "genres",
    "vote_average",
    "popularity_score",
    "ml_rating_count",
)
ARTIFACT_FILES = ("movies.pkl", "content_topk.pkl", "cf_topk.pkl", "item_factors.pkl")


def _load(artifacts_dir=ARTIFACTS_DIR):
    import pickle

    with open(artifacts_dir / "movies.pkl", "rb") as f:
        movies = pickle.load(f)
    with open(artifacts_dir / "content_topk.pkl", "rb") as f:
        content = pickle.load(f)
    with open(artifacts_dir / "cf_topk.pkl", "rb") as f:
        cf = pickle.load(f)
    with open(artifacts_dir / "item_factors.pkl", "rb") as f:
        item_factors = pickle.load(f)
    return movies, content, cf, item_factors


def _finite(values, name, errors):
    arr = np.asarray(values)
    if not np.all(np.isfinite(arr)):
        errors.append(f"{name} contains NaN/Inf")


def validate_artifacts(movies=None, content=None, cf=None, item_factors=None,
                       metadata=None, expected_n_factors=50):
    """Validate artifacts; returns a list of error strings (empty == valid)."""
    if any(a is None for a in (movies, content, cf, item_factors)):
        movies, content, cf, item_factors = _load()
    errors = []

    # --- movies ---
    if not isinstance(movies, pd.DataFrame) or len(movies) == 0:
        errors.append("movies.pkl is not a non-empty DataFrame")
        return errors
    n = len(movies)
    for col in REQUIRED_MOVIE_COLUMNS:
        if col not in movies.columns:
            errors.append(f"movies.pkl missing required column: {col}")
    if "popularity_score" in movies.columns:
        pop = movies["popularity_score"].to_numpy(dtype=float)
        if pop.min() < 0 or pop.max() > 1:
            errors.append(f"popularity_score out of [0,1] range: [{pop.min():.3f}, {pop.max():.3f}]")
        _finite(pop, "popularity_score", errors)

    # --- neighbor tables ---
    for name, table in (("content_topk", content), ("cf_topk", cf)):
        indices = table.get("indices")
        scores = table.get("scores")
        if indices is None or scores is None:
            errors.append(f"{name} missing indices/scores")
            continue
        if indices.shape[0] != n or scores.shape[0] != n:
            errors.append(f"{name} row count {indices.shape[0]} != movies count {n}")
        if indices.shape != scores.shape:
            errors.append(f"{name} indices/scores shapes differ: {indices.shape} vs {scores.shape}")
        valid = indices[indices >= 0]
        if len(valid) and valid.max() >= n:
            errors.append(f"{name} has out-of-range neighbor index {valid.max()} >= {n}")
        _finite(scores, f"{name} scores", errors)

    # --- item_factors ---
    factors = item_factors.get("factors")
    item_bias = item_factors.get("item_bias")
    global_mean = item_factors.get("global_mean")
    catalog = item_factors.get("catalog")
    if factors is None:
        errors.append("item_factors missing factors")
    else:
        if factors.shape[0] != n:
            errors.append(f"item_factors rows {factors.shape[0]} != movies count {n}")
        if factors.shape[1] != expected_n_factors:
            errors.append(
                f"item_factors has {factors.shape[1]} latent factors, expected {expected_n_factors}"
            )
        _finite(factors, "item_factors factors", errors)
    if item_bias is not None:
        _finite(item_bias, "item_factors item_bias", errors)
    if global_mean is not None:
        if not (0 < global_mean < 5):
            errors.append(f"global_mean {global_mean} outside (0, 5)")
    if catalog is not None:
        cat = np.asarray(catalog)
        if len(cat) == 0:
            errors.append("item_factors catalog is empty")
        elif cat.max() >= n:
            errors.append(f"catalog index {cat.max()} >= movies count {n}")

    # --- metadata manifest ---
    if metadata is not None:
        if metadata.get("n_movies") != n:
            errors.append(
                f"metadata n_movies={metadata.get('n_movies')} != actual {n}"
            )
        if metadata.get("n_factors") != expected_n_factors:
            errors.append(
                f"metadata n_factors={metadata.get('n_factors')} != expected {expected_n_factors}"
            )
        for key in ("dataset_version", "model_version", "seed", "build_timestamp"):
            if not metadata.get(key):
                errors.append(f"metadata missing required field: {key}")
    else:
        errors.append("metadata.json missing (run build_data.py to regenerate artifacts)")

    return errors


def load_metadata(path=None):
    path = Path(path) if path else ARTIFACTS_DIR / "metadata.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main():
    metadata = load_metadata()
    errors = validate_artifacts(metadata=metadata)
    if errors:
        print("ARTIFACT VALIDATION FAILED:")
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)
    movies, _, _, _ = _load()
    print(
        f"Artifacts valid: {len(movies)} movies, "
        f"manifest={os.path.exists(ARTIFACTS_DIR / 'metadata.json')}"
    )


if __name__ == "__main__":
    main()