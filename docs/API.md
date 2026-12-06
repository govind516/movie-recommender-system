# API Reference
> No REST API. The interface is the Streamlit session-state contract + CLI/build entry points.

## 01 Conventions

- **Base**: N/A (no HTTP server)
- **Version**: N/A
- **Content-Type**: N/A
- **Pagination**: N/A

## 02 Authentication

No authentication mechanism exists. The app has no login, no sessions server-side, and no user accounts.

- **TMDB API key**: Optional; provided via `TMDB_API_KEY` environment variable or `.streamlit/secrets.toml`. Used only for poster fetch; no auth required for the recommendation logic itself.

## 03 Real Interface Surface

### Streamlit Session-State Contract

The primary user-facing interface is the Streamlit app at `app/main.py`. State is managed entirely in the browser's sessionStorage per browser tab; there is no server-side session.

**Key session-state keys** (in `app/main.py`):

| Key | Type | Origin/Usage |
|---|---|---|
| `rec_count` | int | Slider value (1..10, default 5) |
| `rec_alpha` | float | Slider value (0.0..1.0, default `recommender.DEFAULT_ALPHA=0.5`) |
| `profile` | list of (title, rating) tuples | User-built taste profile (max 10) |
| `loaded_quick` | str | Quick-start profile selection debounce |
| `profile_rating` | float | Current rating slider value (0.5..5.0) |
| `movie_selected` | str | Selected movie title from picker |
| `TMDB_API_KEY` | str | From env var or `st.secrets` |

**Module-level interfaces** (in `app/`):

| Function | Module | Signature | Returns |
|---|---|---|---|
| `recommend_for_movie` | `app/recommender.py` | `(title, count=5, alpha=0.5) → list[dict]` | Top-N movies hybrid-scored; `[]` if title unknown |
| `recommend_for_profile` | `app/recommender.py` | `(user_ratings, count=5, alpha=0.5) → list[dict]` | Top-N movies with SVD fold-in; `[]` if no catalog matches |
| `load_data` | `app/recommender.py` | `() → (movies, content, cf, item_factors)` | Loads all 4 artifacts; raises `FileNotFoundError` if missing |
| `validate_artifacts` | `app/validate.py` | `(metadata=None, expected_n_factors=50) → list[str]` | Validation error list; empty = valid |
| `load_metadata` | `app/validate.py` | `(path=None) → dict|None` | Loads `metadata.json`; `None` if missing |

### CLI / Build Entry Points

| Command | Module | Description |
|---|---|---|
| `python build_data.py` | `build_data.py` | Full rebuild: data/ → artifacts/*.pkl + metadata.json |
| `python build_data.py --top-k 20 --factors 50` | `build_data.py` | Explicit default args rebuild |
| `python -m app.validate` | `app/validate.py` | Validate artifacts; exit 1 on failure |
| `streamlit run app/main.py` | `app/main.py` | Start the Streamlit UI |

### Outbound Calls (TMDB)

| Call | Path | Params | Timeout |
|---|---|---|---|
| `GET https://api.themoviedb.org/3/movie/{movie_id}` | `app/recommender.py:_fetch_poster()` | `api_key`, `language=en-US` | 5 seconds (`HTTP_TIMEOUT = 5`) |

## 04 Webhooks / Outbound

- TMDB poster fetch (see 03 outbound calls)
- No other outbound calls, webhooks, or third-party SDKs

## 05 Error Format

- Validation errors from `python -m app.validate`: each error printed on a separate line prefixed with `  - `
- Streamlit errors: `st.error(...)` with user-facing messages
- TMDB request failure: `_fetch_poster()` returns placeholder URL on `requests.RequestException` or `ValueError`
- Unknown movie title: `recommend_for_movie()` returns `[]`; caller shows "No recommendations found"