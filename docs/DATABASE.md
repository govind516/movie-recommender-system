# Database
> No database. All persistence is file-based.

## 01 Engine & ORM

- **Engine**: None (no database)
- **ORM**: None
- **Migration tool**: None

## 02 Entity Relationship

No entities or relations exist. The app has no database schema, no ORM models, and no migration pipeline.

## 03 Table Schemas

No tables. Data is persisted via the following mechanisms:

| Artifact | Path | Format | Description |
|---|---|---|---|
| TMDB movies | `data/tmdb_5000_movies.csv` | CSV (4,806 movies) | Raw metadata from TMDB 5000 catalog |
| TMDB credits | `data/tmdb_5000_credits.csv` | CSV | Cast/crew credits merging key |
| MovieLens ratings | `data/ml-latest-small/ratings.csv` | CSV (100,836 ratings) | User-movie ratings (0.5–5.0) |
| MovieLens links | `data/ml-latest-small/links.csv` | CSV | Maps movieId ↔ tmdbId |
| Movies artifact | `artifacts/movies.pkl` | pickle (DataFrame) | Processed movies with ml_rating_count, ml_rating_mean, popularity_score |
| Content top-K | `artifacts/content_topk.pkl` | pickle (dict) | TF-IDF neighbor indices/scores |
| CF top-K | `artifacts/cf_topk.pkl` | pickle (dict) | SVD latent neighbor indices/scores |
| Item factors | `artifacts/item_factors.pkl` | pickle (dict) | SVD factors, item_bias, global_mean, catalog |
| Metadata manifest | `artifacts/metadata.json` | JSON | Version/seed/params/coverage (n_movies, model_version, etc.) |
| Evaluation reports | `reports/*.json` | JSON | Per-experiment metrics (NDCG, HR, etc.) |
| Notebooks | `notebooks/recommender_system.ipynb` | IPython notebook | EDA + walkthrough |

## 04 Authorization Policies

No authorization policies apply. There are no users, no sessions, and no access controls because there is no database.

## 05 Migration Rules

No migration rules exist. To change the data pipeline:

1. Modify `build_data.py` output format if needed.
2. Re-run `python build_data.py` to regenerate `artifacts/*.pkl` and `artifacts/metadata.json`.
3. Update `model_version` in `metadata.json` if model behavior changes.
4. Commit new artifacts; do NOT commit `data/ml-latest-small/` (gitignored).
5. Run `python -m app.validate` to verify new artifacts.