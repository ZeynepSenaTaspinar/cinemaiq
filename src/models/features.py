"""
src/models/features.py
======================
Feature engineering for CinemaIQ's hybrid recommendation engine.

Two feature sets are built:

1. **Content features** (item-based)
   TF-IDF matrix over each movie's "soup" (genres + tags + title).
   Used to compute cosine similarity between movies.

2. **Collaborative-filtering matrix** (user-item)
   A sparse user × movie rating matrix fed into the SVD model.
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    ENCODER_FILE,
    ITEM_MATRIX_FILE,
    MODELS_DIR,
    PROCESSED_DIR,
    SIMILARITY_FILE,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Content features
# ---------------------------------------------------------------------------

def build_content_features(movies: pd.DataFrame) -> tuple[sp.csr_matrix, np.ndarray]:
    """
    Fit a TF-IDF vectoriser on the movie "soup" column.

    Returns
    -------
    tfidf_matrix : scipy.sparse.csr_matrix  (n_movies × n_features)
    movie_ids    : np.ndarray               (n_movies,)
    """
    logger.info("Building TF-IDF content features…")
    vectoriser = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"[a-z]{2,}",
        sublinear_tf=True,
    )
    tfidf_matrix = vectoriser.fit_transform(movies["soup"].fillna(""))
    movie_ids    = movies["movieId"].values
    logger.info("TF-IDF matrix shape: %s", tfidf_matrix.shape)
    return tfidf_matrix, movie_ids


def compute_item_similarity(tfidf_matrix: sp.csr_matrix) -> np.ndarray:
    """
    Compute pairwise cosine similarity between all movies.

    For the small dataset (~9 k movies) this is feasible in memory.
    Returns a dense (n_movies × n_movies) float32 array.
    """
    logger.info("Computing pairwise item cosine similarity…")
    sim = cosine_similarity(tfidf_matrix, dense_output=True).astype(np.float32)
    logger.info("Similarity matrix shape: %s", sim.shape)
    return sim


# ---------------------------------------------------------------------------
# Collaborative-filtering matrix
# ---------------------------------------------------------------------------

def build_user_item_matrix(
    ratings: pd.DataFrame,
    movies:  pd.DataFrame,
) -> tuple[sp.csr_matrix, LabelEncoder, LabelEncoder]:
    """
    Build a sparse user × movie rating matrix.

    Returns
    -------
    matrix       : scipy.sparse.csr_matrix  (n_users × n_movies)
    user_encoder : LabelEncoder
    movie_encoder: LabelEncoder
    """
    logger.info("Building user-item matrix…")
    valid_movie_ids = set(movies["movieId"].values)
    r = ratings[ratings["movieId"].isin(valid_movie_ids)].copy()

    user_enc  = LabelEncoder().fit(r["userId"].values)
    movie_enc = LabelEncoder().fit(r["movieId"].values)

    row = user_enc.transform(r["userId"].values)
    col = movie_enc.transform(r["movieId"].values)
    val = r["rating"].values.astype(np.float32)

    matrix = sp.csr_matrix(
        (val, (row, col)),
        shape=(len(user_enc.classes_), len(movie_enc.classes_)),
    )
    logger.info(
        "User-item matrix: %d users × %d movies  (density=%.4f%%)",
        matrix.shape[0], matrix.shape[1],
        100 * matrix.nnz / (matrix.shape[0] * matrix.shape[1]),
    )
    return matrix, user_enc, movie_enc


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_features(
    tfidf_matrix: sp.csr_matrix,
    similarity:   np.ndarray,
    movie_enc:    LabelEncoder,
) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    sp.save_npz(str(ITEM_MATRIX_FILE), tfidf_matrix)
    np.save(str(SIMILARITY_FILE).replace(".npz", ".npy"), similarity)
    with open(ENCODER_FILE, "wb") as fh:
        pickle.dump(movie_enc, fh)
    logger.info("Feature artefacts saved.")


def load_features() -> tuple[sp.csr_matrix, np.ndarray, LabelEncoder]:
    tfidf_matrix = sp.load_npz(str(ITEM_MATRIX_FILE))
    similarity   = np.load(str(SIMILARITY_FILE).replace(".npz", ".npy"))
    with open(ENCODER_FILE, "rb") as fh:
        movie_enc = pickle.load(fh)
    return tfidf_matrix, similarity, movie_enc
