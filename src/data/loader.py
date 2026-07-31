"""
src/data/loader.py
==================
Handles downloading, extracting, and loading the MovieLens small dataset.

The dataset is fetched from GroupLens the first time; subsequent runs use
the cached files under data/raw/.
"""

from __future__ import annotations

import logging
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    LINKS_FILE,
    MOVIELENS_SUBDIR,
    MOVIELENS_URL,
    MOVIELENS_ZIP,
    MOVIES_FILE,
    RATINGS_FILE,
    RAW_DIR,
    TAGS_FILE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Stream-download *url* to *dest*, showing a tqdm progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s → %s", url, dest)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                fh.write(chunk)
                bar.update(len(chunk))


def _extract_zip(zip_path: Path, dest_dir: Path) -> None:
    logger.info("Extracting %s → %s", zip_path, dest_dir)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)


def ensure_raw_data() -> None:
    """Download and extract the MovieLens dataset if not already present."""
    if RATINGS_FILE.exists() and MOVIES_FILE.exists():
        logger.info("Raw data already present — skipping download.")
        return

    if not MOVIELENS_ZIP.exists():
        _download_file(MOVIELENS_URL, MOVIELENS_ZIP)

    # Extract into RAW_DIR; files land at RAW_DIR/ml-latest-small/*.csv
    _extract_zip(MOVIELENS_ZIP, RAW_DIR)

    # Flatten: move CSVs one level up so paths match config constants
    subdir = RAW_DIR / MOVIELENS_SUBDIR
    for csv_file in subdir.glob("*.csv"):
        target = RAW_DIR / csv_file.name
        if not target.exists():
            csv_file.rename(target)
            logger.info("Moved %s → %s", csv_file.name, target)

    logger.info("Raw data ready at %s", RAW_DIR)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_ratings() -> pd.DataFrame:
    """
    Load ratings.csv.

    Returns
    -------
    pd.DataFrame
        Columns: userId (int), movieId (int), rating (float), timestamp (int)
    """
    ensure_raw_data()
    df = pd.read_csv(RATINGS_FILE, dtype={"userId": int, "movieId": int, "rating": float})
    logger.info("Ratings loaded: %s rows", len(df))
    return df


def load_movies() -> pd.DataFrame:
    """
    Load movies.csv.

    Returns
    -------
    pd.DataFrame
        Columns: movieId (int), title (str), genres (str)
    """
    ensure_raw_data()
    df = pd.read_csv(MOVIES_FILE, dtype={"movieId": int})
    logger.info("Movies loaded: %s rows", len(df))
    return df


def load_tags() -> pd.DataFrame:
    """
    Load tags.csv.

    Returns
    -------
    pd.DataFrame
        Columns: userId (int), movieId (int), tag (str), timestamp (int)
    """
    ensure_raw_data()
    df = pd.read_csv(TAGS_FILE, dtype={"userId": int, "movieId": int})
    logger.info("Tags loaded: %s rows", len(df))
    return df


def load_links() -> pd.DataFrame:
    """
    Load links.csv (IMDb / TMDb cross-reference).

    Returns
    -------
    pd.DataFrame
        Columns: movieId (int), imdbId (str), tmdbId (str)
    """
    ensure_raw_data()
    df = pd.read_csv(LINKS_FILE, dtype={"movieId": int, "imdbId": str, "tmdbId": str})
    logger.info("Links loaded: %s rows", len(df))
    return df


def load_all() -> dict[str, pd.DataFrame]:
    """Convenience loader that returns all four DataFrames in a dict."""
    return {
        "ratings": load_ratings(),
        "movies":  load_movies(),
        "tags":    load_tags(),
        "links":   load_links(),
    }
