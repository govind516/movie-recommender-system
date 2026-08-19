import os

import pytest

from app import recommender, validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts")
DATA_FILES = (
    "movies.pkl",
    "content_topk.pkl",
    "cf_topk.pkl",
    "item_factors.pkl",
)


@pytest.fixture(scope="module")
def data():
    return recommender.load_data()


def test_data_files_exist():
    for path in DATA_FILES:
        assert os.path.exists(os.path.join(ARTIFACTS_DIR, path)), f"missing {path}"


def test_movies_schema(data):
    movies, _, _, _ = data
    assert len(movies) > 0
    for column in (
        "movie_id",
        "title",
        "overview",
        "genres",
        "vote_average",
        "popularity_score",
        "ml_rating_count",
        "ml_rating_mean",
    ):
        assert column in movies.columns


def test_neighbor_structure(data):
    movies, content, cf, _ = data
    n = len(movies)
    for neighbors in (content, cf):
        indices, scores = neighbors["indices"], neighbors["scores"]
        assert indices.shape[0] == n
        assert indices.shape == scores.shape
        valid = indices[indices >= 0]
        assert (valid < n).all()


def test_item_factors_structure(data):
    movies, _, _, item_factors = data
    factors = item_factors["factors"]
    assert factors.shape[0] == len(movies)
    assert factors.shape[1] > 0
    assert len(item_factors["catalog"]) > 0
    assert item_factors["catalog"].max() < len(movies)
    assert 0 < item_factors["global_mean"] < 5


def test_recommend_for_movie(data):
    movies, _, _, _ = data
    title = movies["title"].iloc[0]
    results = recommender.recommend_for_movie(title, count=5)
    assert len(results) == 5
    assert len({movie["title"] for movie in results}) == 5
    assert title not in [movie["title"] for movie in results]
    for movie in results:
        assert movie["title"]
        assert "matched_via" in movie
        assert "movie_id" in movie


def test_recommend_for_movie_unknown(data):
    assert recommender.recommend_for_movie("This Movie Does Not Exist") == []


def test_recommend_for_profile(data):
    movies, _, _, _ = data
    liked = [(movies["title"].iloc[0], 5.0), (movies["title"].iloc[1], 4.0)]
    results = recommender.recommend_for_profile(liked, count=5)
    assert len(results) == 5
    rated_titles = {title for title, _ in liked}
    assert not (rated_titles & {movie["title"] for movie in results})
    for movie in results:
        assert movie["matched_via"]


def test_recommend_for_profile_empty(data):
    assert recommender.recommend_for_profile([("Nope", 5.0)], count=5) == []


def test_recommend_for_profile_alpha_range(data):
    movies, _, _, _ = data
    liked = [(movies["title"].iloc[0], 5.0)]
    for alpha in (0.0, 0.6, 1.0):
        results = recommender.recommend_for_profile(liked, count=3, alpha=alpha)
        assert len(results) == 3


def test_artifacts_validate(data):
    movies, content, cf, item_factors = data
    metadata = validate.load_metadata()
    assert metadata is not None
    errors = validate.validate_artifacts(movies, content, cf, item_factors, metadata)
    assert errors == []


def test_validation_catches_bad_factors(data):
    movies, content, cf, item_factors = data
    metadata = validate.load_metadata()
    bad = dict(item_factors)
    bad["factors"] = item_factors["factors"][:, :-1]  # wrong factor count
    errors = validate.validate_artifacts(movies, content, cf, bad, metadata)
    assert any("latent factors" in error for error in errors)


def test_validation_catches_nan(data):
    movies, content, cf, item_factors = data
    metadata = validate.load_metadata()
    bad = dict(item_factors)
    bad["item_bias"] = item_factors["item_bias"].copy()
    bad["item_bias"][0] = float("nan")
    errors = validate.validate_artifacts(movies, content, cf, bad, metadata)
    assert any("NaN/Inf" in error for error in errors)


def test_sparse_profile_fallback(data):
    """Single non-catalog-ish profile still returns content+popularity recs."""
    movies, _, _, _ = data
    results = recommender.recommend_for_profile([(movies["title"].iloc[0], 5.0)], count=5)
    assert len(results) == 5


def test_app_script_runs():
    """Execute the Streamlit script end-to-end; fails on startup exceptions."""
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(ROOT, "app", "main.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 2


def test_app_movie_recommend_flow():
    """Pick a movie and trigger recommendations through the UI."""
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(ROOT, "app", "main.py"), default_timeout=60)
    at.run()
    at.selectbox[0].set_value("Inception")
    at.button[0].click().run()
    assert not at.exception, at.exception


def test_app_profile_flow():
    """Load a quick-start profile and request personalized recommendations."""
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(ROOT, "app", "main.py"), default_timeout=60)
    at.run()
    at.pills[1].set_value("Sci-fi epic")
    at.run()
    assert not at.exception, at.exception
    assert any(b.label == "Get personalized recommendations" for b in at.button)
    at.button[-1].click().run()
    assert not at.exception, at.exception


def test_get_api_key_no_secrets():
    """get_api_key should gracefully handle missing secrets.toml (CI environment)."""
    pytest.importorskip("streamlit.testing.v1")
    from unittest.mock import patch

    with patch("app.main.st.secrets", new_callable=lambda: {"get": lambda k, d: (_ for _ in ()).throw(KeyError())}):
        # Simulate CI: no secrets.toml and no TMDB_API_KEY env var
        with patch.dict("os.environ", {}, clear=True):
            from app.main import get_api_key
            assert get_api_key() == ""