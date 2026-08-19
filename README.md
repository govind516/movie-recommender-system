# Movie Recommender System

A production-grade **hybrid recommender** (content-based + collaborative filtering + popularity)
for movies, with a deployed Streamlit UI. **Live:** [movie-recommender-system-j87x.onrender.com](https://movie-recommender-system-j87x.onrender.com/)

Built on the **TMDB 5000 Movies** catalog joined with **MovieLens latest-small** user ratings.

**UI:** searchable movie picker with genre filters, one-click taste profiles, poster grid with
explainable "why this match" reasons, and model details in the sidebar.

---

## How it works

```
                            ┌──────────────────────────────┐
 TMDB metadata ───────────▶ │  TF-IDF over overview/genres │  content similarity
 (overview/genres/          │  /keywords/cast/crew (+stem) │  (top-K neighbors)
  keywords/cast/crew)       └──────────────────────────────┘
                                                                            ┌──▶ "Because you picked…"  (top-K, α blend)
                            ┌──────────────────────────────┐                │
 MovieLens ratings ───────▶ │  TruncatedSVD (50 factors)   │───────────────┤
 (user-item matrix)         │  latent item factors         │  CF similarity  │  score = α·CF + (1−α)·content + popularity
                            │  item bias, global mean      │  + user fold-in │
                            └──────────────────────────────┘                │
                                                                            └──▶ "Personalize" (fold-in ranking)
                                                                                  └ rank by latent interaction u·fᵢ
```

All heavy computation happens **at build time** into ~5 MB `artifacts/*.pkl`; the deployed app
only needs numpy/pandas. Runtime fallbacks: unknown movie → empty result; no neighbors →
popularity; sparse profile → adaptive α (content + popularity dominate).

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python 3.11 (`runtime.txt`) |
| UI | Streamlit 1.61 (`app/main.py`) |
| Build/ML | scikit-learn (TF-IDF, TruncatedSVD, cosine), NLTK stemming |
| Data | pandas / numpy / scipy |
| Deployment | Render (Streamlit) — CI via GitHub Actions |

## Datasets & coverage

| Source | Content | Size |
|---|---|---|
| TMDB 5000 (Kaggle) | metadata: overview, genres, keywords, cast, crew | 4,806 movies |
| MovieLens latest-small | real user ratings (0.5–5.0) | 9,742 movies, 100,836 ratings |

After joining via `links.csv`: **3,535 matched movies (73.5%)**, 70,194 ratings used after
filtering users with ≥5 ratings — **69.6% of all MovieLens ratings** are in the matched catalog.
Full counts are recorded in `artifacts/metadata.json`.

## Evaluation

Leakage-safe protocol (`recsys/` + `scripts/`): per-user **temporal holdout** (primary) and
random 3-way split (secondary); SVD fit on training only; user fold-in on training only;
ranking scored over the **full catalog with no negative sampling**. Hyperparameters (α, popularity
weight) tuned on validation; final models scored once on the untouched test split.

| Protocol | Best model | NDCG@10 | HR@10 | R@10 | P@10 |
|---|---|---|---|---|---|
| Random split (536 users) | **hybrid** (α=0.5) | **0.122** | **0.431** | 0.131 | 0.062 |
| Per-user temporal (356 users) | **hybrid** (α=0.5) | **0.043** | **0.081** | 0.082 | 0.008 |
| Rating prediction | SVD RMSE 0.920 vs item-mean 0.948 | | | | |

**Key finding:** ranking by the SVD latent interaction term `u·fᵢ` gives HR@10 ≈ 0.50; ranking by
raw predicted rating `μ + bᵢ + u·fᵢ` gives ≈ 0.003 (per-item bias dominates). Prediction and
ranking are separate objectives — the app ranks by interaction, shows predicted rating as display.

**Experiments (evidence in `reports/*.json`):**
- LightGBM learning-to-rank — **rejected** (NDCG 0.019 vs hybrid 0.084)
- Sentence-BERT content vectors — **rejected** (HR@10 0.007 vs TF-IDF 0.021)
- Stemming — kept (marginal); SVD 20/50/100 factors — 50 kept; α default **0.5, pop-w 0.3**

## Setup

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # app runtime
pip install -r requirements-dev.txt      # build + experiments (adds sklearn, torch…)

python build_data.py                     # rebuild artifacts/ from data/ (optional)
python -m app.validate                   # validate artifacts
pytest                                   # 13 tests
streamlit run app/main.py                # run the app
```

TMDB posters: set `TMDB_API_KEY` env var or `.streamlit/secrets.toml` (see
`.streamlit/secrets.toml.example`). Set `MOVIE_ARTIFACTS_DIR` to override the artifacts dir.

## Repo structure

```
app/                  Streamlit UI (main.py) + core logic (recommender.py) + validation (validate.py)
artifacts/            Trained top-K artifacts + metadata.json manifest (committed)
recsys/               Reusable leakage-safe evaluation package (splits, metrics, runner)
scripts/              Experiments + notebook generator (tune, eval, cold-start, LTR, SBERT, ablations)
notebooks/            recommender_system.ipynb (EDA + walkthrough)
reports/              JSON results for every experiment (embeddings .npy gitignored)
data/                 Raw TMDB CSVs + MovieLens latest-small (ml-latest-small not committed)
tests/                pytest suite
build_data.py         Training pipeline: data/ -> artifacts/
.github/workflows/ci.yml   install → pytest → artifact validation → smoke test (no retrain)
```

## CI / CD

- **CI (GitHub Actions):** Python 3.11 → `pip install` → `pytest` → `python -m app.validate` →
  Streamlit smoke test. Artifacts are committed; CI never retrains.
- **Deploy:** push to `main` auto-deploys on Render (Python 3.11 via `runtime.txt`).
  Render start command: `streamlit run app/main.py`.

## Limitations

- MovieLens latest-small is small (610 users); larger variants would strengthen CF.
- Brand-new movies (no ratings) rely on content + popularity only.
- Artifacts are pickled per model version; bump `model_version` in `metadata.json` on rebuilds.