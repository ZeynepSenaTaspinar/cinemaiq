"""
src/data/preprocessor.py
========================
Cleans, filters, and enriches the raw MovieLens DataFrames so they are
ready for feature engineering and model training.

Key transformations
-------------------
* Remove low-activity users and rarely-rated movies.
* Parse the year from movie titles.
* Explode pipe-separated genres into a clean list column.
* Aggregate tags per movie into a single text blob.
* Build a combined "soup" text used by the TF-IDF content model.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import MIN_RATINGS_PER_MOVIE, MIN_RATINGS_PER_USER

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(
    ratings: pd.DataFrame,
    movies:  pd.DataFrame,
    tags:    pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full pre-processing pipeline.

    Parameters
    ----------
    ratings, movies, tags : pd.DataFrame
        Raw DataFrames from the data loader.

    Returns
    -------
    (clean_ratings, enriched_movies) : tuple of pd.DataFrame
    """
    logger.info("Starting pre-processing pipeline…")

    movies  = _clean_movies(movies)
    tags    = _clean_tags(tags)
    ratings = _clean_ratings(ratings)

    # Filter sparse users / movies
    ratings, movies = _apply_min_activity_filter(ratings, movies)

    # Enrich movies with aggregated tags and text soup
    movies = _add_tag_soup(movies, tags)
    movies = _add_rating_stats(movies, ratings)

    logger.info(
        "Pre-processing complete — %d ratings | %d movies",
        len(ratings), len(movies),
    )
    return ratings, movies


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """Parse year, clean title, split genres."""
    df = movies.copy()

    # Extract year from title: "Toy Story (1995)" → year=1995, title="Toy Story"
    year_pattern = re.compile(r"\((\d{4})\)\s*$")
    df["year"]  = df["title"].str.extract(year_pattern, expand=False).astype("Int64")
    df["title"] = df["title"].str.replace(year_pattern, "", regex=True).str.strip()

    # Genres: pipe-separated string → list
    df["genre_list"] = df["genres"].apply(
        lambda g: [] if g == "(no genres listed)" else g.split("|")
    )

    logger.info("Movies cleaned — %d rows", len(df))
    return df


def _clean_tags(tags: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and strip tags; drop nulls."""
    df = tags.copy()
    df = df.dropna(subset=["tag"])
    df["tag"] = df["tag"].str.lower().str.strip()
    df = df[df["tag"].str.len() > 1]
    logger.info("Tags cleaned — %d rows", len(df))
    return df


def _clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate user–movie pairs (keep last), validate rating range."""
    df = ratings.copy()
    df = df.drop_duplicates(subset=["userId", "movieId"], keep="last")
    df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5.0)]
    logger.info("Ratings cleaned — %d rows", len(df))
    return df


def _apply_min_activity_filter(
    ratings: pd.DataFrame,
    movies:  pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Iteratively filter out users and movies that fall below activity
    thresholds (may require multiple passes when thresholds interact).
    """
    for iteration in range(5):  # max 5 passes
        n_before = len(ratings)

        # Filter movies
        movie_counts = ratings["movieId"].value_counts()
        valid_movies = movie_counts[movie_counts >= MIN_RATINGS_PER_MOVIE].index
        ratings = ratings[ratings["movieId"].isin(valid_movies)]

        # Filter users
        user_counts = ratings["userId"].value_counts()
        valid_users = user_counts[user_counts >= MIN_RATINGS_PER_USER].index
        ratings = ratings[ratings["userId"].isin(valid_users)]

        if len(ratings) == n_before:
            logger.info("Activity filter converged after %d passes", iteration + 1)
            break

    movies = movies[movies["movieId"].isin(ratings["movieId"].unique())]
    logger.info(
        "After activity filter — %d ratings | %d movies | %d users",
        len(ratings), len(movies), ratings["userId"].nunique(),
    )
    return ratings.reset_index(drop=True), movies.reset_index(drop=True)


def _add_tag_soup(movies: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate user tags per movie and combine with genres and title
    to create a rich text representation used by TF-IDF.
    """
    # Aggregate tags
    tag_agg = (
        tags.groupby("movieId")["tag"]
        .apply(lambda t: " ".join(t.tolist()))
        .reset_index()
        .rename(columns={"tag": "tags_text"})
    )
    df = movies.merge(tag_agg, on="movieId", how="left")
    df["tags_text"] = df["tags_text"].fillna("")

    # Content soup: genres (repeated for weight) + tags + title words
    df["soup"] = (
        df["genre_list"].apply(lambda gs: " ".join(gs) + " " + " ".join(gs))
        + " "
        + df["tags_text"]
        + " "
        + df["title"]
    )
    df["soup"] = df["soup"].str.lower().str.strip()
    return df


def _add_rating_stats(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Attach mean rating and rating count to each movie."""
    stats = (
        ratings.groupby("movieId")["rating"]
        .agg(mean_rating="mean", rating_count="count")
        .reset_index()
    )
    stats["mean_rating"] = stats["mean_rating"].round(2)
    df = movies.merge(stats, on="movieId", how="left")
    df["mean_rating"]  = df["mean_rating"].fillna(0.0)
    df["rating_count"] = df["rating_count"].fillna(0).astype(int)

    # Weighted rating (Bayesian / IMDb-style): prevents movies with 1 rating of 5★
    # from dominating top-lists.
    C = df["mean_rating"].mean()   # global mean
    m = df["rating_count"].quantile(0.60)  # minimum count threshold
    df["weighted_rating"] = (
        (df["rating_count"] / (df["rating_count"] + m)) * df["mean_rating"]
        + (m / (df["rating_count"] + m)) * C
    ).round(3)
    return df
