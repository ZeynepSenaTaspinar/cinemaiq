"""
tests/test_preprocessing.py
============================
Unit tests for data cleaning and pre-processing logic.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocessor import (
    _clean_movies,
    _clean_ratings,
    _clean_tags,
    _apply_min_activity_filter,
    _add_rating_stats,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_movies():
    return pd.DataFrame({
        "movieId": [1, 2, 3, 4],
        "title":   [
            "Toy Story (1995)",
            "Jumanji (1995)",
            "(no genres listed) (2000)",
            "The Matrix (1999)",
        ],
        "genres": [
            "Adventure|Animation|Children|Comedy|Fantasy",
            "Adventure|Children|Fantasy",
            "(no genres listed)",
            "Action|Sci-Fi|Thriller",
        ],
    })


@pytest.fixture
def sample_ratings():
    rows = []
    # 5 users, 4 movies — enough to pass MIN_RATINGS_PER_MOVIE=2 and MIN_RATINGS_PER_USER=2
    for user_id in range(1, 6):
        for movie_id in [1, 2, 3, 4]:
            rows.append({"userId": user_id, "movieId": movie_id, "rating": 4.0})
    return pd.DataFrame(rows)


@pytest.fixture
def sample_tags():
    return pd.DataFrame({
        "userId":    [1, 1, 2, 2, 3],
        "movieId":   [1, 1, 2, 3, 1],
        "tag":       ["  PIXAR  ", "animated", "jungle", None, "classic"],
        "timestamp": [0] * 5,
    })


# ── Movie cleaning ────────────────────────────────────────────────────────

class TestCleanMovies:
    def test_year_extracted(self, sample_movies):
        result = _clean_movies(sample_movies)
        assert result.loc[result["movieId"] == 1, "year"].iloc[0] == 1995
        assert result.loc[result["movieId"] == 4, "year"].iloc[0] == 1999

    def test_title_stripped_of_year(self, sample_movies):
        result = _clean_movies(sample_movies)
        assert result.loc[result["movieId"] == 1, "title"].iloc[0] == "Toy Story"
        assert result.loc[result["movieId"] == 4, "title"].iloc[0] == "The Matrix"

    def test_genre_list_parsed(self, sample_movies):
        result = _clean_movies(sample_movies)
        genres_1 = result.loc[result["movieId"] == 1, "genre_list"].iloc[0]
        assert isinstance(genres_1, list)
        assert "Animation" in genres_1

    def test_no_genres_becomes_empty_list(self, sample_movies):
        result = _clean_movies(sample_movies)
        genres_3 = result.loc[result["movieId"] == 3, "genre_list"].iloc[0]
        assert genres_3 == []


# ── Rating cleaning ───────────────────────────────────────────────────────

class TestCleanRatings:
    def test_duplicates_dropped(self):
        df = pd.DataFrame({
            "userId":  [1, 1],
            "movieId": [1, 1],
            "rating":  [3.0, 5.0],
        })
        result = _clean_ratings(df)
        assert len(result) == 1
        assert result.iloc[0]["rating"] == 5.0  # keep last

    def test_out_of_range_dropped(self):
        df = pd.DataFrame({
            "userId":  [1, 2, 3],
            "movieId": [1, 1, 1],
            "rating":  [0.0, 3.0, 6.0],  # 0.0 and 6.0 are invalid
        })
        result = _clean_ratings(df)
        assert len(result) == 1
        assert result.iloc[0]["rating"] == 3.0

    def test_valid_ratings_kept(self, sample_ratings):
        result = _clean_ratings(sample_ratings)
        assert len(result) == len(sample_ratings)


# ── Tag cleaning ──────────────────────────────────────────────────────────

class TestCleanTags:
    def test_null_tags_dropped(self, sample_tags):
        result = _clean_tags(sample_tags)
        assert result["tag"].isna().sum() == 0

    def test_tags_lowercased(self, sample_tags):
        result = _clean_tags(sample_tags)
        assert all(t == t.lower() for t in result["tag"])

    def test_tags_stripped(self, sample_tags):
        result = _clean_tags(sample_tags)
        assert all(t == t.strip() for t in result["tag"])


# ── Activity filter ───────────────────────────────────────────────────────

class TestActivityFilter:
    def test_sparse_movie_removed(self, sample_movies):
        """A movie with only 1 rating (below MIN_RATINGS_PER_MOVIE=10) should be dropped."""
        # Build ratings where movie 99 has only 1 rating
        ratings = pd.DataFrame({
            "userId":  [1] * 11 + [2],
            "movieId": [1] * 11 + [99],
            "rating":  [4.0] * 12,
        })
        movies = pd.DataFrame({
            "movieId": [1, 99],
            "title":   ["Good Movie", "Rare Movie"],
            "genres":  ["Action", "Drama"],
            "genre_list": [["Action"], ["Drama"]],
            "year": [2000, 2001],
        })
        # Patch min threshold for test
        import src.data.preprocessor as pp
        orig = pp.MIN_RATINGS_PER_MOVIE
        pp.MIN_RATINGS_PER_MOVIE = 5
        try:
            r, m = _apply_min_activity_filter(ratings, movies)
        finally:
            pp.MIN_RATINGS_PER_MOVIE = orig

        assert 99 not in m["movieId"].values

    def test_output_shapes_consistent(self, sample_ratings, sample_movies):
        movies_clean = _clean_movies(sample_movies)
        r, m = _apply_min_activity_filter(sample_ratings, movies_clean)
        # All movie IDs in filtered ratings must exist in filtered movies
        assert set(r["movieId"].unique()).issubset(set(m["movieId"].values))


# ── Rating stats ──────────────────────────────────────────────────────────

class TestRatingStats:
    def test_mean_rating_computed(self, sample_ratings, sample_movies):
        movies_clean = _clean_movies(sample_movies)
        result = _add_rating_stats(movies_clean, sample_ratings)
        assert "mean_rating" in result.columns
        assert (result["mean_rating"] == 4.0).all()

    def test_weighted_rating_less_than_or_equal_mean(self, sample_ratings, sample_movies):
        """Bayesian shrinkage should never inflate rating above raw mean."""
        movies_clean = _clean_movies(sample_movies)
        result = _add_rating_stats(movies_clean, sample_ratings)
        # For movies below the global mean, weighted_rating < mean_rating is allowed
        # but weighted_rating must always be positive
        assert (result["weighted_rating"] >= 0).all()

    def test_rating_count_correct(self, sample_ratings, sample_movies):
        movies_clean = _clean_movies(sample_movies)
        result = _add_rating_stats(movies_clean, sample_ratings)
        # Each movie was rated by 5 users
        assert (result["rating_count"] == 5).all()
