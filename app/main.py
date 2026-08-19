import html
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import recommender, validate

MAX_PROFILE_MOVIES = 10
MAX_MATCH_OPTIONS = 30
ALL_GENRES = "All"

QUICK_PROFILES = {
    "Sci-fi epic": [
        ("Interstellar", 5.0),
        ("Inception", 5.0),
        ("The Matrix", 4.5),
        ("Avatar", 4.0),
    ],
    "Superhero action": [
        ("The Dark Knight", 5.0),
        ("Iron Man", 4.5),
        ("Avengers: Age of Ultron", 4.0),
    ],
    "Crime thriller": [
        ("The Dark Knight", 5.0),
        ("Pulp Fiction", 5.0),
        ("The Departed", 4.5),
    ],
    "Animated family": [
        ("Toy Story", 5.0),
        ("Inside Out", 4.5),
        ("Up", 4.5),
    ],
}

CARD_CSS = """
<style>
.rec-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 20px;
  margin-top: 12px;
}
.rec-card {
  background: #14181d;
  border: 1px solid #2a2f36;
  border-radius: 10px;
  overflow: hidden;
  transition: transform .15s ease, box-shadow .15s ease;
}
.rec-card:hover {
  transform: translateY(-4px);
  box-shadow: 0 10px 26px rgba(0,0,0,.5);
}
.rec-card img {
  width: 100%;
  aspect-ratio: 2 / 3;
  object-fit: cover;
  display: block;
  background: #1f242a;
}
.rec-body { padding: 10px 12px 14px; }
.rec-title { font-weight: 700; font-size: 14px; line-height: 1.25; }
.rec-meta { color: #f5c518; font-size: 12px; margin: 4px 0 8px; }
.rec-tags span {
  display: inline-block;
  background: #22262e;
  color: #9fb0c0;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 10px;
  margin: 0 3px 3px 0;
}
.rec-why { color: #6d7d8d; font-size: 11px; margin-top: 6px; }
details.rec-details { margin-top: 8px; }
details.rec-details summary { cursor: pointer; color: #8ab4f8; font-size: 12px; }
details.rec-details p { color: #b7c2cc; font-size: 12px; line-height: 1.45; }
</style>
"""


@st.cache_resource
def get_session():
    return requests.Session()


@st.cache_data(show_spinner=False)
def load_data():
    return recommender.load_data()


@st.cache_data(show_spinner=False)
def fetch_posters(movie_ids):
    return recommender.fetch_posters(movie_ids, get_api_key())


def get_api_key():
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        try:
            key = st.secrets.get("TMDB_API_KEY", "")
        except Exception:
            key = ""
    return key


def inject_css():
    st.markdown(CARD_CSS, unsafe_allow_html=True)


def sidebar_settings():
    with st.sidebar:
        st.markdown("### Recommendation settings")
        st.slider(
            "Number of recommendations",
            1,
            10,
            5,
            key="rec_count",
        )
        st.slider(
            "Collaborative weight",
            0.0,
            1.0,
            recommender.DEFAULT_ALPHA,
            0.1,
            help="0.0 = purely content-based, 1.0 = purely collaborative.",
            key="rec_alpha",
        )
        st.divider()


def sidebar_about(metadata):
    with st.sidebar:
        with st.expander("About this app"):
            st.markdown(
                "Hybrid recommender: **TF-IDF content similarity** + **SVD collaborative "
                "filtering** + a popularity prior, over TMDB 5000 and MovieLens data."
            )
            if metadata:
                st.markdown(
                    f"- Catalog: **{metadata['n_movies']}** movies\n"
                    f"- Model: **{metadata['model_version']}** (50 SVD factors)\n"
                    f"- Ratings: **{metadata['n_ratings_ml']:,}** from MovieLens\n"
                    f"- Coverage: **{metadata['ratings_coverage_pct']:.1f}%** of ML ratings\n"
                    f"- Built: {metadata['build_timestamp'][:10]}"
                )
            st.markdown(
                "Evaluation: per-user temporal holdout, tuned hybrid achieves "
                "**NDCG@10 0.043 / HitRate@10 0.081** (details in the repo README)."
            )


def pick_movie(movies, key_prefix, show_genres=True):
    genres = sorted({g for gs in movies["genres"] for g in gs})
    if show_genres:
        st.pills(
            "Genre filter",
            [ALL_GENRES] + genres,
            default=ALL_GENRES,
            key=f"{key_prefix}_genre",
        )
    search = st.text_input(
        "Search",
        placeholder="Start typing a title…",
        key=f"{key_prefix}_search",
    )

    pool = movies
    if show_genres and st.session_state.get(f"{key_prefix}_genre") != ALL_GENRES:
        genre = st.session_state[f"{key_prefix}_genre"]
        pool = movies[movies["genres"].apply(lambda gs: genre in gs)]
    if search.strip():
        matches = pool[pool["title"].str.contains(search.strip(), case=False, regex=False)]
    else:
        matches = pool.nlargest(MAX_MATCH_OPTIONS, "vote_count")
    matches = matches.head(MAX_MATCH_OPTIONS)

    options = matches["title"].tolist()
    if not options:
        st.caption("No movies match your filters.")
        return None
    return st.selectbox("Choose a movie", options, key=f"{key_prefix}_pick")


def movie_card_html(movie, poster, query_genres=None):
    title = html.escape(movie["title"])
    overview = html.escape(movie["overview"] or "No synopsis available.")
    year = f" · {int(movie['year'])}" if movie.get("year") else ""
    badges = []
    if movie["vote_average"]:
        badges.append(f"&#9733; {movie['vote_average']:.1f}")
    if movie.get("predicted_rating"):
        badges.append(f"predicted {movie['predicted_rating']:.1f}&#9733;")
    meta = " &nbsp;&middot;&nbsp; ".join(badges) + year
    tags = "".join(f"<span>{html.escape(g)}</span>" for g in movie["genres"][:4])

    why = []
    if movie.get("matched_via"):
        why.append(html.escape(movie["matched_via"]))
    if query_genres:
        shared = sorted(set(movie["genres"]) & set(query_genres))
        if shared:
            why.append(f"Shared genres: {', '.join(html.escape(g) for g in shared[:3])}")
    why_html = "".join(f'<div class="rec-why">{w}</div>' for w in why)

    return f"""
    <div class="rec-card">
      <img src="{poster}" loading="lazy" alt="{title}">
      <div class="rec-body">
        <div class="rec-title">{title}</div>
        <div class="rec-meta">{meta}</div>
        <div class="rec-tags">{tags}</div>
        {why_html}
        <details class="rec-details"><summary>Synopsis</summary><p>{overview}</p></details>
      </div>
    </div>"""


def render_results(results, query_genres=None):
    posters = fetch_posters([movie["movie_id"] for movie in results])
    cards = [movie_card_html(movie, poster, query_genres) for movie, poster in zip(results, posters)]
    st.markdown(f'<div class="rec-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def movie_mode(movies):
    selected = pick_movie(movies, "movie")
    if not selected:
        return
    if st.button("Recommend similar movies", type="primary"):
        with st.spinner("Finding similar movies..."):
            results = recommender.recommend_for_movie(
                selected, st.session_state["rec_count"], st.session_state["rec_alpha"]
            )
        if not results:
            st.info("No recommendations found for this movie.")
        else:
            query_genres = movies.loc[movies["title"] == selected, "genres"].iloc[0]
            render_results(results, query_genres)


def quick_start(profiles):
    choice = st.pills(
        "Quick start — one-click taste profiles",
        list(profiles),
        key="quick_profile",
        default=None,
    )
    if choice and st.session_state.get("loaded_quick") != choice:
        st.session_state["profile"] = profiles[choice]
        st.session_state["loaded_quick"] = choice
        st.rerun()


def profile_mode(movies):
    st.caption(
        "Rate a few movies you like (or dislike) and the system will build a taste profile "
        "and recommend unseen movies using collaborative filtering + content matching."
    )

    quick_start(QUICK_PROFILES)

    st.markdown("### Add a rating")
    col_pick, col_rating, col_add = st.columns([3, 1, 1])
    with col_pick:
        selected = pick_movie(movies, "profile", show_genres=False)
    with col_rating:
        st.slider("Your rating", 0.5, 5.0, 4.0, 0.5, key="profile_rating")
    with col_add:
        st.write("")
        if st.button("Add to profile", key="profile_add"):
            if selected:
                _add_to_profile(selected, st.session_state["profile_rating"])
            else:
                st.toast("Pick a movie first.")

    rated = st.session_state.get("profile", [])
    if not rated:
        st.info("Add at least one movie above to get personalized recommendations.")
        return

    st.markdown("**Your taste profile**")
    for i, (title, value) in enumerate(rated):
        left, right = st.columns([5, 1])
        with left:
            st.markdown(f"- **{title}** — {value:.1f}★")
        with right:
            if st.button("Remove", key=f"remove_{i}"):
                st.session_state["profile"] = [
                    (t, v) for j, (t, v) in enumerate(rated) if j != i
                ]
                st.rerun()
    if len(rated) >= MAX_PROFILE_MOVIES:
        st.warning(f"Maximum of {MAX_PROFILE_MOVIES} movies supported.")

    if st.button("Get personalized recommendations", type="primary"):
        with st.spinner("Building your taste profile..."):
            results = recommender.recommend_for_profile(
                rated, st.session_state["rec_count"], st.session_state["rec_alpha"]
            )
        if not results:
            st.info("No recommendations found. Try adding more movies or different titles.")
        else:
            render_results(results)


def _add_to_profile(title, rating):
    profile = list(st.session_state.get("profile", []))
    profile = [(t, r) for t, r in profile if t != title]
    profile.append((title, rating))
    st.session_state["profile"] = profile[-MAX_PROFILE_MOVIES:]


def main():
    st.set_page_config(page_title="Movie Recommender", layout="wide")
    inject_css()

    metadata = validate.load_metadata()
    sidebar_about(metadata)
    sidebar_settings()

    st.title("Movie Recommender System")
    st.caption(
        "Hybrid recommendations: TF-IDF content similarity + SVD collaborative filtering "
        "over the TMDB 5000 and MovieLens datasets. Search, pick a movie, or build a taste profile."
    )

    validation_errors = validate.validate_artifacts(metadata=metadata)
    if validation_errors:
        st.error(
            "Artifact validation failed. Please rebuild with `python build_data.py` "
            "and restart the app.\n\n"
            + "\n".join(f"- {error}" for error in validation_errors)
        )
        st.stop()

    try:
        movies, _, _, _ = load_data()
    except FileNotFoundError:
        st.error(
            "Data files not found. Please run `python build_data.py` to generate the "
            "artifacts, then restart the app."
        )
        st.stop()

    if not get_api_key():
        st.warning(
            "TMDB API key not configured — posters will show a placeholder. "
            "Add it to `.streamlit/secrets.toml` (see `secrets.toml.example`) "
            "or set the `TMDB_API_KEY` environment variable."
        )

    tab_movie, tab_profile = st.tabs(["Pick a movie", "Personalize"])
    with tab_movie:
        movie_mode(movies)
    with tab_profile:
        profile_mode(movies)


if __name__ == "__main__":
    main()