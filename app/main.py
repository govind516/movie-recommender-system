import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import recommender, validate

MAX_PROFILE_MOVIES = 10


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
        key = st.secrets.get("TMDB_API_KEY", "")
    return key


def movie_card(movie, show_explanation=True):
    st.image(movie["poster"], width=180)
    st.markdown(
        f"""<div style="text-align: center; font-size: 15px; font-weight: bold;">{movie["title"]}</div>""",
        unsafe_allow_html=True,
    )
    badges = []
    if movie["vote_average"]:
        badges.append(f"★ {movie['vote_average']:.1f}")
    if movie.get("predicted_rating"):
        badges.append(f"predicted {movie['predicted_rating']:.1f}★")
    if badges:
        st.markdown(
            f"""<div style="text-align: center; color: #f5c518;">{'  |  '.join(badges)}</div>""",
            unsafe_allow_html=True,
        )
    if show_explanation and movie.get("matched_via"):
        st.markdown(
            f"""<div style="text-align: center; font-size: 11px; color: #888;">{movie["matched_via"]}</div>""",
            unsafe_allow_html=True,
        )
    genres = ", ".join(movie["genres"])
    with st.expander("Details"):
        if genres:
            st.markdown(f"**Genres:** {genres}")
        if movie["overview"]:
            st.write(movie["overview"])


def render_results(results):
    posters = fetch_posters([movie["movie_id"] for movie in results])
    for movie, poster in zip(results, posters):
        movie["poster"] = poster
    columns = st.columns(len(results))
    for column, movie in zip(columns, results):
        with column:
            movie_card(movie)


def movie_mode(movies, similarity):
    col_pick, col_count, col_alpha = st.columns([3, 1, 1])
    with col_pick:
        selected = st.selectbox("Pick a movie:", movies["title"].tolist(), key="pick_movie")
    with col_count:
        count = st.slider("Recommendations", 1, 10, 5, key="movie_count")
    with col_alpha:
        alpha = st.slider(
            "Collaborative weight",
            0.0,
            1.0,
            recommender.DEFAULT_ALPHA,
            0.1,
            help="0.0 = purely content-based, 1.0 = purely collaborative.",
            key="movie_alpha",
        )

    if st.button("Recommend", type="primary"):
        with st.spinner("Finding similar movies..."):
            results = recommender.recommend_for_movie(selected, count, alpha)
        if not results:
            st.info("No recommendations found for this movie.")
        else:
            render_results(results)


def profile_mode(movies):
    st.caption(
        "Rate a few movies you like (or dislike) and the system will build a taste profile "
        "and recommend unseen movies using collaborative filtering + content matching."
    )

    titles = movies["title"].tolist()
    col_pick, col_rating, col_add = st.columns([3, 2, 1])
    with col_pick:
        pick = st.selectbox("Movie", titles, key="profile_pick")
    with col_rating:
        rating = st.slider("Your rating", 0.5, 5.0, 4.0, 0.5, key="profile_rating")
    with col_add:
        st.write("")
        if st.button("Add", key="profile_add", use_container_width=True):
            _add_to_profile(pick, rating)

    if st.session_state.get("profile"):
        rated = st.session_state["profile"]
        st.markdown("**Your taste profile:**")
        for title, value in rated:
            st.markdown(f"- {title} — {value:.1f}★")
        if len(rated) >= MAX_PROFILE_MOVIES:
            st.warning(f"Maximum of {MAX_PROFILE_MOVIES} movies supported.")

        col_rec, col_clear, col_alpha = st.columns([2, 1, 1])
        with col_rec:
            rec_count = st.slider("Recommendations", 1, 10, 5, key="profile_count")
        with col_clear:
            st.write("")
            if st.button("Clear profile", use_container_width=True):
                st.session_state["profile"] = []
                st.rerun()
        with col_alpha:
            alpha = st.slider(
                "Collaborative weight",
                0.0,
                1.0,
                recommender.DEFAULT_ALPHA,
                0.1,
                key="profile_alpha",
            )

        if st.button("Get recommendations", type="primary"):
            with st.spinner("Building your taste profile..."):
                results = recommender.recommend_for_profile(rated, rec_count, alpha)
            if not results:
                st.info(
                    "No recommendations found. Try adding more movies or different titles."
                )
            else:
                render_results(results)
    else:
        st.info("Add at least one movie above to get personalized recommendations.")


def _add_to_profile(title, rating):
    profile = list(st.session_state.get("profile", []))
    profile = [(t, r) for t, r in profile if t != title]
    profile.append((title, rating))
    st.session_state["profile"] = profile[-MAX_PROFILE_MOVIES:]


def main():
    st.set_page_config(page_title="Movie Recommender", page_icon=":clapper:", layout="wide")

    st.title("Movie Recommender System")
    st.caption(
        "Hybrid recommendations: TF-IDF content similarity + SVD collaborative filtering "
        "over the TMDB 5000 and MovieLens datasets."
    )

    validation_errors = validate.validate_artifacts(metadata=validate.load_metadata())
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
        movie_mode(movies, None)
    with tab_profile:
        profile_mode(movies)


if __name__ == "__main__":
    main()