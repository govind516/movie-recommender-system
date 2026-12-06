# Task Roadmap
> Phase 2 mapped to PRD core features; no backend/API to build

## 00 How to Use

Complete one task at a time. Check it off only when verified (`[x]`).

## Phase 1 — Foundation

- [x] **Project skeleton** — Repo structure, `runtime.txt`, `requirements.txt`, `.github/workflows/ci.yml`
- [x] **Build pipeline** — `build_data.py` end-to-end: data/ → artifacts/*.pkl + metadata.json
- [x] **Artifact validation** — `app/validate.py:validate_artifacts()` with schema checks
- [x] **Runtime loading** — `app/recommender.py:load_data()` reads pickles read-only
- [x] **Basic recommendation** — `recommend_for_movie()` and `recommend_for_profile()` functions
- [x] **Streamlit UI skeleton** — `app/main.py` with tab layout, sidebar, CSS injection
- [x] **Test suite** — `tests/test_app.py` (17 tests) passing via `pytest`
- [x] **CI pipeline** — GitHub Actions: pytest → validate → smoke test (no retrain)

## Phase 2 — Core MVP (mapped to PRD.md)

- [x] **Pick-a-movie flow** — PRD FR-01..FR-03: search, select movie, `recommend_for_movie()` (Built)
- [x] **Quick-start profiles** — PRD FR-04: one-click taste profiles (Sci-fi epic, Superhero action, Crime thriller, Animated family) (Built)
- [x] **Profile-based personalization** — PRD FR-02..FR-05: `recommend_for_profile()` with SVD fold-in and adaptive alpha (Built)
- [x] **TMDB poster fetch** — PRD FR-07: `fetch_posters()` with 5s timeout, placeholder fallback (Built)
- [x] **Genre filtering in picker** — PRD FR-08: `st.pills` genre pills filter movie pool (Built)
- [x] **Search input** — PRD FR-09: case-insensitive title substring filtering (Built)
- [x] **Model metadata in sidebar** — PRD FR-10: `sidebar_about()` shows n_movies, model_version, ratings coverage, build_timestamp (Built)
- [x] **Artifact validation at startup** — PRD FR-06: `validate_artifacts()` runs in `main()` before UI loads (Built)
- [x] **Fallback behavior** — PRD FR-03..FR-05: unknown movie → []; no neighbors → popularity; sparse profile → adaptive alpha (Built)

## Phase 3 — Polish & Monetization

- [ ] Add dark/light theme toggle (not currently implemented)
- [ ] Export recommendation results to CSV (not currently implemented)
- [ ] Add user accounts / persistent profiles (explicitly out of scope)
- [ ] Integrate LightGBM learning-to-rank (experimentally rejected; see README)
- [ ] Add Sentence-BERT content vectors (experimentally rejected; see README)

## Icebox

- [ ] A/B test different α values (0.3 vs 0.5 vs 0.7)
- [ ] Add runtime retrain trigger (explicitly out of scope)
- [ ] Deploy to custom domain with HTTPS (Render subdomain suffice)
- [ ] Add CLI flag for batch recommendation generation