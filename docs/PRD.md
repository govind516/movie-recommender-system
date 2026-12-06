# Product Requirements Document
> Hybrid movie recommender: TF-IDF content + TruncatedSVD collaborative + popularity blend

## 01 Product Overview

| Product Name | Movie Recommender System | Tagline | Hybrid recommender (content-based + collaborative filtering + popularity) |
|---|---|---|---|
| Description | A production-grade movie recommendation engine combining TF-IDF over TMDB metadata, TruncatedSVD collaborative filtering from MovieLens ratings, and a popularity prior. All computation happens at build time; the deployed Streamlit UI only loads precomputed artifacts. | | |

## 02 Problem

Users need personalized movie discovery without browsing endless catalogs. A hybrid approach combining content similarity (TMDB overview/genres/keywords), collaborative filtering (Matrix factorization via TruncatedSVD), and popularity priors can surface relevant movies. However, real-time ranking over 5,000+ movies requires precomputation; the app must deliver instant recommendations without on-demand model training.

## 03 Goals

- Deliver top-K movie recommendations in under 2 seconds at runtime
- Blend three signal types: collaborative (SVD latent interaction), content (TF-IDF cosine), and popularity (Bayesian vote average)
- Provide explainable "why this match" reasons (matched via: content, collaborative, or both)
- Support both movie-pick and profile-based personalization flows
- Maintain leakage-safe evaluation: all SVD/fold-in fits on training data only

## 04 Target Users

- **Casual movie viewer**: "I want something like Inception, with high-rated similar movies."
- **Taste profile builder**: "I like a few movies — show me others I'll enjoy based on my ratings."
- **First-time user**: No personal history → fall back to content + popularity.

> **User Need** — First-time user with no ratings: "Show me popular highly-rated movies matching my selected genre, since I have no personal history yet."

## 05 Core MVP Features

| Feature | What it does | Status |
|---|---|---|
| Pick a movie | Search/filter movies, pick one, get "similar movies" via hybrid blending | Built |
| Quick start profiles | One-click taste profiles (Sci-fi epic, Superhero action, Crime thriller, Animated family) | Built |
| Personalize (profile mode) | Rate movies, build a taste profile, get personalized CF + content recommendations | Built |
| TMDB poster fetch | Poster images from TMDB API, placeholder when key missing | Built |
| Model metadata | Sidebar shows catalog size, model version, ratings coverage, build timestamp | Built |

## 06 User Flows

**Flow 1 — Pick-a-movie → Recommendations**
1. User opens app, chooses "Pick a movie" tab
2. User searches or selects a movie from the grid
3. User clicks "Recommend similar movies"
4. App loads data, calls `recommender.recommend_for_movie()` with the selected title
5. Results displayed as poster grid with "why this match" reasons (matched_via field)
6. Posters fetched from TMDB (or placeholder if no API key)

**Flow 2 — Profile → Personalized recommendations**
1. User chooses "Personalize" tab
2. User clicks a quick-start profile OR rates movies individually
3. User clicks "Get personalized recommendations"
4. App calls `recommender.recommend_for_profile()` with rated movie list
5. Results displayed as poster grid with predicted rating and matched_via
6. SVD fold-in used only on user's training-rated movies

**Flow 3 — Quick start**
1. User clicks "Quick start — one-click taste profiles"
2. User selects a profile (e.g., "Sci-fi epic")
3. Pre-rated movies loaded into profile state
4. User can add/remove ratings
5. "Get personalized recommendations" becomes active

## 07 Functional Requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | `recommend_for_movie(title, count, alpha)` returns top-N movies hybrid-scored by content + CF + popularity | Must |
| FR-02 | `recommend_for_profile(user_ratings, count, alpha)` returns top-N movies with SVD fold-in and adaptive alpha | Must |
| FR-03 | Unknown movie title → returns [] (caller shows friendly message) | Must |
| FR-04 | Movie with no usable content/collaborative neighbors → top-N by popularity | Must |
| FR-05 | Sparse/weak user profile → collaborative influence dampened, content + popularity dominate | Must |
| FR-06 | Artifact validation at startup: `python -m app.validate` checks all .pkl files | Must |
| FR-07 | TMDB posters: fetch with 5-second timeout; fallback to placeholder on failure | Must |
| FR-08 | Genre filtering in movie picker: filter by selected genre from pills | Must |
| FR-09 | Search input filters movie list by title substring (case-insensitive) | Must |
| FR-10 | Sidebar shows model metadata: n_movies, model_version, n_ratings_ml, ratings_coverage_pct, build_timestamp | Must |

## 08 Non-Functional Requirements

| ID | Requirement | Target |
|---|---|---|
| NF-01 | Runtime startup < 5 seconds (artifact loading only) | Must |
| NF-02 | Recommendation response < 2 seconds | Must |
| NF-03 | Artifact files < 10 MB total | Must |
| NF-04 | No database queries at runtime | Must |
| NF-05 | No on-demand model training at runtime | Must |
| NF-06 | Streamlit UI compatible with dark theme (config.toml) | Must |
| NF-07 | TMDB API key optional — app degrades gracefully without posters | Must |
| NF-08 | Evaluation leakage-safe: SVD/fold-in fit on training split only | Must |

## 09 Success Metrics

- NDCG@10 ≥ 0.043 (per-user temporal holdout, hybrid α=0.5)
- HitRate@10 ≥ 0.081 (per-user temporal holdout, hybrid α=0.5)
- Rating prediction RMSE ≤ 0.920 (SVD vs item-mean)
- Recommendation response time < 2 seconds
- Artifact size < 5 MB
- 95% of movies have at least one usable neighbor (content or collaborative)

## 10 Out of Scope

- No database (no SQL, no MongoDB, no persistence layer)
- No REST HTTP API (the app is purely a local/Streamlit UI)
- No user accounts or server-side session storage
- No real-time model training or hyperparameter tuning
- No negative sampling in evaluation
- No LightGBM learning-to-rank (experimentally rejected)
- No Sentence-BERT content vectors (experimentally rejected)