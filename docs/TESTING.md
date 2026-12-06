# Testing
> Environment vars, pytest commands, and pre-deployment checklist

## 01 Environment Variables

| Name | Required | Example | Where used |
|---|---|---|---|
| `TMDB_API_KEY` | No (optional) | `c580f6dce7e50d39cd32cb307668a823` | `app/recommender.py:_fetch_poster()` — if missing, posters show placeholder; also read via `st.secrets.get("TMDB_API_KEY")` in `app/main.py:get_api_key()` |
| `MOVIE_ARTIFACTS_DIR` | No (optional) | `artifacts` | `app/recommender.py:ARTIFACTS_DIR` and `app/validate.py:ARTIFACTS_DIR` — override default path (`<repo>/artifacts`) |
| `TMDB_API_KEY` env var takes priority over `.streamlit/secrets.toml`; if neither is set, `get_api_key()` returns `""` and all posters display the placeholder. |

No `.env` file exists in the repo. The only env vars are the two above.

## 02 Verification Commands

```bash
# Install dependencies
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # app runtime (streamlit, pandas, numpy, requests)
pip install -r requirements-dev.txt      # build + experiments (sklearn, nltk, pytest, ...)

# Build pipeline: data/ -> artifacts/
python build_data                     # full rebuild (slow); args: --top-k 20 --factors 50 --outdir artifacts
python build_data --top-k 20 --factors 50   # defaults, explicit

# Artifact validation (exit 1 on failure)
python -m app.validate

# Test suite (pytest.ini: testpaths=tests, addopts=-q, pythonpath=.)
pytest                                   # 17 tests in tests/test_app.py
pytest -q                                # exact CI invocation

# Run the app locally
streamlit run app/main.py                # port 8501

# CI smoke test form
streamlit run app/main.py --server.headless true --server.port 8502

# Verify runtime modules import
python -c "from app import validate, recommender; print('runtime modules OK')"
```

## 03 Critical User Journeys (manual test scripts)

**Journey 1 — Pick a movie and get recommendations**
1. Start the app: `streamlit run app/main.py`
2. Wait for the app to load and artifact validation to pass
3. Go to "Pick a movie" tab
4. Select a movie (e.g., "Inception") from the selectbox
5. Click "Recommend similar movies"
6. Verify poster grid appears with "why this match" reasons
7. Verify at least some posters load (or placeholders if no TMDB key)

**Journey 2 — Build a taste profile and get personalized recommendations**
1. Go to "Personalize" tab
2. Click "Quick start — one-click taste profiles"
3. Select a profile (e.g., "Sci-fi epic")
4. Rate a movie using the slider and "Add to profile"
5. Click "Get personalized recommendations"
6. Verify results appear with predicted ratings and matched_via labels

**Journey 3 — Verify artifact validation failure**
1. Delete or corrupt an artifact .pkl file
2. Restart the app
3. Verify `st.error` appears with "Artifact validation failed" message
4. Rebuild with `python build_data.py` and restart

## 04 Edge Cases

| Scenario | Expected behavior |
|---|---|
| Unknown movie title in `recommend_for_movie()` | Returns `[]`; caller shows "No recommendations found for this movie." |
| Movie with no usable content/collaborative neighbors | Returns top-N by popularity (`.pkl` fallback) |
| Sparse user profile (few rated movies in catalog) | Adaptive alpha reduces collaborative influence; content + popularity dominate |
| No TMDB API key configured | Posters show placeholder URL; `st.warning` in sidebar prompts for key |
| Corrupted/invalid artifacts at startup | `validate_artifacts()` errors; `st.stop()` halts UI until rebuild |
| Empty user rating profile in `recommend_for_profile()` | Returns `[]`; info message: "Add at least one movie above to get personalized recommendations." |

## 05 Pre-Deployment Checklist

- [ ] Run `python build_data.py` (if any model/code change that affects artifact shape)
- [ ] Run `python -m app.validate` — must exit 0 (no errors)
- [ ] Run `pytest -q` — all 17 tests must pass
- [ ] Verify `TMDB_API_KEY` is set (Render dashboard env var or `.streamlit/secrets.toml`)
- [ ] Confirm `model_version` in `artifacts/metadata.json` reflects current build
- [ ] Check that `data/ml-latest-small/` is NOT committed (gitignored)
- [ ] Confirm `artifacts/*.pkl` ARE committed (they are large but necessary)
- [ ] Verify no secrets.toml, .env, .pkl files in `.gitignore` violations
- [ ] Run `python -c "from app import validate, recommender; print('runtime modules OK')"` — import check
- [ ] Deploy on Render: push to `main` → GitHub Actions CI → auto-deploy