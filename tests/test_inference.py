"""
tests/test_inference.py
========================
Unit tests for the RecommendationEngine inference logic.

We mock all file-based artefacts so the tests run without a trained model.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.inference import RecommendationEngine


# ── Helpers ───────────────────────────────────────────────────────────────

def _make_mock_movies(n: int = 10) -> pd.DataFrame:
    return pd.DataFrame({
        "movieId":        list(range(1, n + 1)),
        "title":          [f"Film {i}" for i in range(1, n + 1)],
        "year":           [1990 + i for i in range(n)],
        "genres":         ["Action|Drama"] * n,
        "genre_list":     [["Action", "Drama"]] * n,
        "mean_rating":    [4.0] * n,
        "rating_count":   [100 + i * 10 for i in range(n)],
        "weighted_rating":[3.8 + i * 0.01 for i in range(n)],
        "soup":           [f"action drama film {i}" for i in range(n)],
        "tags_text":      [""] * n,
    })


def _make_mock_engine(movies_df: pd.DataFrame) -> RecommendationEngine:
    """Create an engine with mocked artefacts (no disk I/O)."""
    engine = RecommendationEngine.__new__(RecommendationEngine)
    engine._movies    = movies_df
    engine._id_to_idx = {int(mid): idx for idx, mid in enumerate(movies_df["movieId"])}
    n = len(movies_df)
    # Identity-like similarity: movie i is most similar to itself, then neighbours
    sim = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(n):
            sim[i, j] = max(0.0, 1.0 - abs(i - j) * 0.1)
    engine._sim       = sim
    engine._svd       = None
    engine._movie_enc = None
    engine._loaded    = True
    return engine


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def movies_df():
    return _make_mock_movies(n=10)


@pytest.fixture
def engine(movies_df):
    return _make_mock_engine(movies_df)


# ── get_top_movies ────────────────────────────────────────────────────────

class TestGetTopMovies:
    def test_returns_n_results(self, engine):
        results = engine.get_top_movies(n=5)
        assert len(results) == 5

    def test_returns_dicts(self, engine):
        results = engine.get_top_movies(n=3)
        for r in results:
            assert isinstance(r, dict)
            assert "movie_id" in r
            assert "title" in r

    def test_sorted_by_weighted_rating(self, engine):
        results = engine.get_top_movies(n=5)
        ratings = [r["weighted_rating"] for r in results]
        assert ratings == sorted(ratings, reverse=True)

    def test_n_capped_at_available(self, engine, movies_df):
        results = engine.get_top_movies(n=100)
        assert len(results) <= len(movies_df)


# ── recommend_similar ─────────────────────────────────────────────────────

class TestRecommendSimilar:
    def test_source_movie_excluded(self, engine):
        recs = engine.recommend_similar(movie_id=1, n=5)
        ids  = [r["movie_id"] for r in recs]
        assert 1 not in ids

    def test_returns_n_results(self, engine):
        recs = engine.recommend_similar(movie_id=1, n=4)
        assert len(recs) == 4

    def test_unknown_movie_falls_back_to_popular(self, engine):
        recs = engine.recommend_similar(movie_id=9999, n=3)
        assert len(recs) == 3  # falls back to get_top_movies

    def test_each_rec_is_dict_with_title(self, engine):
        recs = engine.recommend_similar(movie_id=2, n=3)
        for r in recs:
            assert "title" in r
            assert "movie_id" in r


# ── search ────────────────────────────────────────────────────────────────

class TestSearch:
    def test_finds_by_substring(self, engine):
        results = engine.search("Film 3", limit=5)
        assert any("Film 3" in r["title"] for r in results)

    def test_case_insensitive(self, engine):
        results = engine.search("film", limit=10)
        assert len(results) > 0

    def test_empty_query_returns_empty(self, engine):
        results = engine.search("", limit=5)
        assert results == []

    def test_short_query_returns_empty(self, engine):
        results = engine.search("X", limit=5)
        # single char should match nothing since len < 2 is handled by API layer
        # engine itself does substring; "X" won't match "Film N"
        assert len(results) == 0


# ── get_movie_details ─────────────────────────────────────────────────────

class TestGetMovieDetails:
    def test_returns_correct_movie(self, engine):
        details = engine.get_movie_details(1)
        assert details is not None
        assert details["movie_id"] == 1

    def test_returns_none_for_unknown(self, engine):
        assert engine.get_movie_details(9999) is None

    def test_all_expected_keys_present(self, engine):
        details = engine.get_movie_details(1)
        expected = {"movie_id", "title", "year", "genres", "mean_rating",
                    "rating_count", "weighted_rating"}
        assert expected.issubset(set(details.keys()))


# ── recommend_for_user ────────────────────────────────────────────────────

class TestRecommendForUser:
    def test_rated_movies_excluded(self, engine):
        ratings = [{"movie_id": 1, "rating": 5.0},
                   {"movie_id": 2, "rating": 4.0}]
        recs = engine.recommend_for_user(ratings, n=5)
        ids  = [r["movie_id"] for r in recs]
        assert 1 not in ids
        assert 2 not in ids

    def test_returns_list_of_dicts(self, engine):
        ratings = [{"movie_id": 1, "rating": 4.5}]
        recs = engine.recommend_for_user(ratings, n=3)
        assert isinstance(recs, list)
        for r in recs:
            assert isinstance(r, dict)

    def test_empty_ratings_returns_popular(self, engine):
        recs = engine.recommend_for_user([], n=5)
        # Falls back to popularity
        assert len(recs) > 0
