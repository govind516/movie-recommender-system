"""Shared loading boilerplate for experiment scripts."""

import json
import os

import recsys.data as data


def load_all(movies="data/tmdb_5000_movies.csv",
             credits="data/tmdb_5000_credits.csv",
             ratings_path="data/ml-latest-small/ratings.csv",
             links="data/ml-latest-small/links.csv"):
    movies_df = data.load_movies(movies, credits)
    tmdb_order = movies_df["movie_id"].tolist()
    ratings, movie_id_to_tmdb, tmdb_to_movie_id = data.load_ratings(
        ratings_path, links, set(tmdb_order)
    )
    return movies_df, tmdb_order, ratings, movie_id_to_tmdb, tmdb_to_movie_id


def save_report(name, payload):
    os.makedirs("reports", exist_ok=True)
    path = os.path.join("reports", name)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    print(f"Saved report: {path}")
    return path


def _json_default(obj):
    if hasattr(obj, "item"):  # numpy scalars
        return obj.item()
    return str(obj)


def load_report(name):
    path = os.path.join("reports", name)
    with open(path) as f:
        return json.load(f)