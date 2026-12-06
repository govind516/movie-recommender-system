# Agent Instructions
> Rules and commands for working on the Movie Recommender System — a build-time hybrid recommender with a Streamlit UI and no server-side state.

## 01 Purpose

This repo ships a **hybrid movie recommender** (TF-IDF content + TruncatedSVD collaborative + popularity blend) as a Streamlit app. All heavy computation happens **at build time** in `build_data.py`, which writes ~5 MB of pickle artifacts to `artifacts/`. The deployed runtime (`app/main.py` + `app/recommender.py`) only needs numpy/pandas and loads those artifacts read-only.

Your job as an agent: change code without breaking the artifact contract, the leakage-safe evaluation package, or the CI pipeline in `.github/workflows/ci.yml`.

## 02 Before You Start

Read these in order before making any non-trivial change:

1. `docs/PRD.md` — what the product is, which features are Built vs Planned, and what is explicitly out of scope (no database, no HTTP API).
2. `docs/DESIGN_SYSTEM.md` — the real Streamlit theme (`.streamlit/config.toml`) and custom card CSS in `app/main.py`; there is no full design system, so do not invent one.
3. `docs/ARCHITECTURE.md` — build-time vs runtime split, directory map, and the deploy target (Render).
4. `docs/DATABASE.md` — there is no database; persistence is CSVs, `artifacts/*.pkl`, and `reports/*.json`.
5. `docs/API.md` — there is no REST API; the interface is the Streamlit session-state contract plus CLI entry points.
6. `docs/TASKS.md` — what is already built (`[x]`) versus planned (`[ ]`); do not re-implement checked items.
7. `docs/TESTING.md` — exact commands, env vars, and the manual journeys to verify a change.

Also read `README.md` — it is the authoritative source for the architecture diagram, tech stack, and evaluation numbers.

## 03 General Rules

- Never train models at app startup. All training lives in `build_data.py` and `recsys/`; the runtime only loads `artifacts/*.pkl`.
- Never commit `.streamlit/secrets.toml`, `venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, or `reports/embeddings_*.npy` (all gitignored — see `.gitignore`).
- `data/ml-latest-small/` is required locally but **not committed**; only `data/tmdb_5000_movies.csv` and `data/tmdb_5000_credits.csv` are tracked.
- Artifacts are committed. If you change `build_data.py` output shape, you must rebuild (`python build_data.py`) and update `app/validate.py` checks plus `tests/test_app.py` in the same change.
- Bump `model_version` in `artifacts/metadata.json` (written by `build_data.py:save_metadata`) on any rebuild that changes model behavior.
- Keep evaluation leakage-safe: SVD, item biases, and user fold-in fit on training ratings only (`recsys/data.py` docstring is the contract).
- CI never retrains. Do not add training steps to `.github/workflows/ci.yml`.
- No emoji in docs or UI strings. Match the existing tone: plain Markdown, tables, blockquotes.

## 04 Coding Conventions

- **Python 3.11** pinned by `runtime.txt` (`python-3.11.16`); no `pyproject.toml`, no linter (no ruff/flake8/black/mypy config exists) — match the surrounding style manually.
- Two-layer layout, keep it strict:
  - `app/` — runtime only: `main.py` (Streamlit UI), `recommender.py` (pure logic, no Streamlit imports), `validate.py` (artifact checks, runnable as `python -m app.validate`).
  - `recsys/` — offline evaluation package (`data.py`, `evaluate.py`, `metrics.py`, `run.py`). It imports `build_data` for loaders; the UI must never import `recsys`.
- Naming: functions `snake_case`, module constants `UPPER_SNAKE` (e.g. `DEFAULT_ALPHA`, `MIN_CF_RATINGS`, `TOP_K`).
- Constants live at module top: `app/recommender.py` (`DEFAULT_ALPHA = 0.5`, `POPULARITY_WEIGHT = 0.15`, `MIN_CF_RATINGS = 3`, `HTTP_TIMEOUT = 5`), `build_data.py` (`MIN_USER_RATINGS = 5`, `MIN_VOTES = 100`).
- Streamlit widget keys are prefixed per mode (`movie_*`, `profile_*`) — preserve the prefix scheme in `app/main.py:pick_movie`.
- Experiment scripts under `scripts/` use `argparse` with a `--k` flag and write JSON via `recsys.run.save_report`.
- Dependencies: runtime pins in `requirements.txt`, build/eval pins in `requirements-dev.txt` (which includes `-r requirements.txt`).

## 05 Component Reuse Rules

- **`app/recommender.py` is the single recommendation surface.** Call `recommend_for_movie(title, count, alpha)` and `recommend_for_profile(user_ratings, count, alpha)` — do not re-implement blending logic in `main.py`. Both return a list of dicts shaped by `_row()` (`title`, `year`, `overview`, `genres`, `vote_average`, `popularity_score`, `ml_rating_mean`, `ml_rating_count`, `movie_id`, plus `matched_via`, `score`, optional `predicted_rating`).
- **`app/validate.py`** is the only artifact gate. `main()` runs it at UI startup; CI runs `python -m app.validate`. Reuse `validate_artifacts()` / `load_metadata()` instead of ad-hoc pickle checks.
- **`build_data.py` helpers are shared** with evaluation: `recsys/data.py` reuses `load_tmdb`, `load_ratings`, `popularity_scores`, and `PorterStemmer` from `build_data`. Change them together.
- **`recsys/run.py`** provides `load_all()`, `save_report(name, payload)`, `load_report(name)` — every experiment script uses these; do not write raw `json.dump` calls in `scripts/`.
- **Poster fetching** lives only in `app/recommender.py` (`fetch_posters` / `_fetch_poster`); the UI wraps it with `@st.cache_data` in `app/main.py`.
- **HTML rendering**: reuse `movie_card_html()` and `render_results()` in `app/main.py`; all user-facing strings interpolated into HTML must go through `html.escape()` as those functions already do.

## 06 Security Boundaries

- **Secrets**: `TMDB_API_KEY` comes from the environment or `.streamlit/secrets.toml` (gitignored; template at `.streamlit/secrets.toml.example`). Never print it, never hardcode it, never commit `secrets.toml`.
- **No auth model**: the app has no login, no sessions server-side, no user accounts. Streamlit session state is per-browser-tab only — never store anything sensitive there.
- **No database, no API server** — nothing to scope or authorize; do not add one without updating `docs/DATABASE.md` and `docs/API.md`.
- **Pickle trust boundary**: `artifacts/*.pkl` are pickle files — loading untrusted pickles executes arbitrary code. Only load artifacts built by this repo's `build_data.py`.
- **HTML injection**: `app/main.py` uses `st.markdown(..., unsafe_allow_html=True)` for cards. Every interpolated value must be `html.escape()`-ed (titles, overviews, genres, reasons). Poster URLs come only from TMDB (`https://image.tmdb.org/t/p/w500`) or the fixed placeholder constant.
- **Outbound calls**: the only network calls are TMDB API/image requests with a 5-second timeout (`HTTP_TIMEOUT = 5` in `app/recommender.py`). No other egress exists.

## 07 Useful Commands

```bash
# setup
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # app runtime (streamlit, pandas, numpy, requests)
pip install -r requirements-dev.txt      # build + experiments (sklearn, nltk, pytest, lightgbm, ...)

# build pipeline: data/ -> artifacts/
python build_data.py                     # full rebuild (slow); args: --top-k 20 --factors 50 --outdir artifacts
python build_data.py --top-k 20 --factors 50   # defaults, explicit
python -m app.validate                   # artifact validation (exit 1 on failure)

# test (pytest.ini: testpaths=tests, addopts=-q, pythonpath=.)
pytest                                   # 17 tests in tests/test_app.py
pytest -q                                # exact CI invocation

# run the app
streamlit run app/main.py                # local dev (port 8501)
streamlit run app/main.py --server.headless true --server.port 8502   # CI smoke-test form

# evaluation / experiments (write JSON to reports/)
python scripts/eval_protocols.py --k 10 --seed 42
python scripts/tune_hybrid.py --split temporal --k 10
python scripts/cold_start.py --k 10
python scripts/ablation_experiments.py --k 10
python scripts/ltr_experiment.py --k 10
python scripts/semantic_experiment.py --k 10
python scripts/generate_notebook.py      # regenerates notebooks/recommender_system.ipynb

# lint / typecheck: none configured in this repo (no ruff, black, flake8, mypy, pyproject.toml)
```

## 08 When Unsure

- **Behavior of a recommendation** → read `app/recommender.py` (module docstring lists the fallbacks) and the constants at its top.
- **Whether an artifact change is valid** → run `python -m app.validate`; the checks in `app/validate.py` are the contract.
- **Evaluation number or metric** → `reports/*.json` is the evidence; `README.md` summarizes it. Never quote numbers not present there.
- **Whether something already exists** → check `docs/TASKS.md` checkboxes and grep `app/`, `recsys/`, `scripts/` before building.
- **Before a big change** (new dependency, new data source, any DB/API, changes to `build_data.py` output format): state the plan, list the files you will touch, and confirm against `docs/PRD.md` scope — database and HTTP API are explicitly out of scope.