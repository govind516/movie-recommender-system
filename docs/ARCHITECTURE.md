# Architecture
> Build-time → runtime hybrid recommender with Streamlit UI, deployed on Render

## 01 System Overview

```
                              ┌──────────────────────────────┐
 TMDB metadata ────────────────▶ │  TF-IDF over overview/genres/ │
 (overview/genres/keywords/cast/crew) │  content similarity (top-K) │
                              └──────────────────────────────┘
                                                                              ┌──▶ "Because you picked…" (top-K, α blend)
                                                                            │
                              ┌──────────────────────────────┐                │
 MovieLens ratings ────────────▶ │  TruncatedSVD (50 factors)   │───────────────┤
 (user-item matrix)            │  latent item factors         │  CF similarity │  score = α·CF + (1−α)·content + popularity
                              │  item bias, global mean      │  + user fold-in │
                              └──────────────────────────────┘                │
                                                                              └──▶ "Personalize" (fold-in ranking)
                                                                                   └ rank by latent interaction u·fᵢ
```

**Build-time** (`build_data.py`): Reads `data/tmdb_5000_movies.csv`, `data/tmdb_5000_credits.csv`, `data/ml-latest-small/ratings.csv`, `data/ml-latest-small/links.csv` → writes ~5 MB `artifacts/*.pkl`.

**Runtime** (`app/main.py` + `app/recommender.py`): Loads artifacts read-only; only numpy/pandas needed; optional TMDB API calls for posters (5-second timeout).

## 02 Tech Stack

| Layer | Technology | Version | Why |
|---|---|---|---|
| Language | Python | 3.11 (`runtime.txt`) | Pinned by `runtime.txt` |
| UI | Streamlit | 1.61 (`app/main.py`) | Local + Render deployment |
| Build/ML | scikit-learn | 1.3.2 (`requirements-dev.txt`) | TF-IDF, TruncatedSVD, cosine similarity |
| Data | pandas / numpy / scipy | 2.2.3 / 1.26.4 / 1.11.4 | Artifact dataframes, matrices, sparse |
| Deployment | Render | Python 3.11 | GitHub Actions CI → auto-deploy on `main` push |
| Outbound API | TMDB (The Movie Database) | — | Poster fetch; 5-second timeout (`HTTP_TIMEOUT = 5`) |
| Experiment deps | lightgbm, sentence-transformers | optional | Rejected experiments; not loaded at runtime |

## 03 Project Structure

```
app/                  Streamlit UI (main.py) + core logic (recommender.py) + validation (validate.py)
artifacts/            Trained top-K artifacts + metadata.json manifest (committed pickles ~5 MB)
recsys/               Reusable leakage-safe evaluation package (data.py, evaluate.py, metrics.py, run.py)
scripts/              Experiments + notebook generator (tune, eval, cold-start, LTR, ablations, SBERT)
notebooks/            EDA + walkthrough notebook (recommender_system.ipynb)
reports/              JSON results for every experiment (embeddings .npy gitignored)
data/                 Raw TMDB CSVs + MovieLens latest-small (ml-latest-small not committed; only tmdb CSVs tracked)
build_data.py         Training pipeline: data/ -> artifacts/
.github/workflows/ci.yml   Install → pytest → artifact validation → smoke test (no retrain)
```

## 04 Request / Data Lifecycle (1 main flow)

1. **Build**: `python build_data.py` reads raw data CSVs → computes TF-IDF content similarity, fits TruncatedSVD on training ratings, computes CF top-K from latent factors, calculates per-movie popularity, writes `artifacts/*.pkl` + `artifacts/metadata.json`.
2. **Validate**: At app startup, `app/validate.py:validate_artifacts()` loads all .pkl files and checks schema/consistency; exits with error if invalid.
3. **Load**: `app/recommender.py:load_data()` reads `artifacts/movies.pkl`, `artifacts/content_topk.pkl`, `artifacts/cf_topk.pkl`, `artifacts/item_factors.pkl` into numpy/pandas objects.
4. **Recommend**: `recommend_for_movie(title, count, alpha)` or `recommend_for_profile(user_ratings, count, alpha)` → hybrid score = α·CF + (1−α)·content + popularity prior; fallbacks to popularity if neighbors missing.
5. **Poster fetch**: `fetch_posters(movie_ids, api_key)` → TMDB API with 5-second timeout; falls back to placeholder URL if no key or request fails.
6. **Render**: Streamlit UI displays poster grid with "why this match" reasons, predicted ratings, and genre tags; all interpolated HTML values go through `html.escape()`.

## 05 Storage Strategy

| Artifact | Path | Format | Size | Description |
|---|---|---|---|---|
| movies.pkl | `artifacts/movies.pkl` | pickle (DataFrame) | ~3 MB | Metadata + per-movie stats (ml_rating_mean, ml_rating_count, popularity_score) |
| content_topk.pkl | `artifacts/content_topk.pkl` | pickle (dict {indices, scores}) | ~1 MB | TF-IDF neighbor indices/cosine scores, shape (N, TOP_K=20) |
| cf_topk.pkl | `artifacts/cf_topk.pkl` | pickle (dict {indices, scores}) | ~1 MB | SVD latent neighbor indices/cosine scores, shape (N, TOP_K=20) |
| item_factors.pkl | `artifacts/item_factors.pkl` | pickle (dict {factors, item_bias, global_mean, catalog}) | ~500 KB | SVD factors (N×50), item biases, global mean, catalog of rated positions |
| metadata.json | `artifacts/metadata.json` | JSON manifest | ~1 KB | Version/seed/params/coverage manifest (n_movies, model_version, n_ratings_ml, ratings_coverage_pct, build_timestamp, etc.) |

**No database** — all persistence is file-based (CSVs in `data/`, pickles in `artifacts/`, JSON reports in `reports/`).

## 06 External Integrations

| Service | Purpose | Configured via |
|---|---|---|
| TMDB API | Poster images for recommended movies | `TMDB_API_KEY` env var or `.streamlit/secrets.toml` |
| MovieLens 100k/ml-latest-small | User ratings for collaborative filtering | Hardcoded relative paths (`data/ml-latest-small/`) |

## 07 Deployment Target

- **Platform**: Render (https://movie-recommender-system-j87x.onrender.com)
- **Start command**: `streamlit run app/main.py`
- **Python version**: 3.11 (`runtime.txt`: `python-3.11.16`)
- **CI/CD**: GitHub Actions (`.github/workflows/ci.yml`) — push to `main` auto-deploys
- **Build pipeline**: CI installs deps → runs `pytest` → runs `python -m app.validate` → deploys (artifacts already committed, no retrain)
- **Dependencies**: `requirements.txt` (runtime) + `requirements-dev.txt` (build/experiments)

## 08 Scalability & Future Notes

- Larger MovieLens variants (1M/25M users) would strengthen CF but are not currently available
- New movies without ratings rely on content + popularity only (already handled by fallbacks)
- Artifacts pickled per model version; bump `model_version` in `metadata.json` on rebuilds
- No horizontal scaling needed: single Streamlit process; all computation precommitted
- Potential: add Redis caching for TMDB poster fetches if API rate-limiting becomes an issue
- No backend/API expansion planned — database and HTTP API are explicitly out of scope