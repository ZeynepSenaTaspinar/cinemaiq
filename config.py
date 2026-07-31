"""
config.py — Central configuration for CinemaIQ.

All tuneable hyper-parameters, paths, and constants live here so they are
easy to find, change, and document.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR      = Path(__file__).resolve().parent
DATA_DIR      = BASE_DIR / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR    = BASE_DIR / "models_store"

# Input files (populated by data loader)
RATINGS_FILE  = RAW_DIR / "ratings.csv"
MOVIES_FILE   = RAW_DIR / "movies.csv"
TAGS_FILE     = RAW_DIR / "tags.csv"
LINKS_FILE    = RAW_DIR / "links.csv"

# Artefact files produced by the training pipeline
ITEM_MATRIX_FILE   = PROCESSED_DIR / "item_feature_matrix.npz"
MOVIE_META_FILE    = PROCESSED_DIR / "movies_meta.parquet"
SIMILARITY_FILE    = PROCESSED_DIR / "item_similarity.npz"
SVD_MODEL_FILE     = MODELS_DIR / "svd_model.pkl"
ENCODER_FILE       = MODELS_DIR / "movie_id_encoder.pkl"

# ---------------------------------------------------------------------------
# Dataset — MovieLens small (ml-latest-small, ~100 k ratings)
# ---------------------------------------------------------------------------

MOVIELENS_URL = (
    "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
)
MOVIELENS_ZIP      = RAW_DIR / "ml-latest-small.zip"
MOVIELENS_SUBDIR   = "ml-latest-small"

# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------

MIN_RATINGS_PER_MOVIE = 10   # Drop movies with fewer ratings than this
MIN_RATINGS_PER_USER  = 5    # Drop users who rated fewer movies than this

# ---------------------------------------------------------------------------
# TF-IDF / Content-based
# ---------------------------------------------------------------------------

TFIDF_MAX_FEATURES = 5_000
TFIDF_NGRAM_RANGE  = (1, 2)

# ---------------------------------------------------------------------------
# Collaborative filtering (SVD via Surprise)
# ---------------------------------------------------------------------------

SVD_N_FACTORS  = 50
SVD_N_EPOCHS   = 20
SVD_LR_ALL     = 0.005
SVD_REG_ALL    = 0.02
SVD_RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Hybrid weighting  (content_score * W_CONTENT + cf_score * W_CF)
# ---------------------------------------------------------------------------

W_CONTENT = 0.45
W_CF      = 0.55

# ---------------------------------------------------------------------------
# Recommendation defaults
# ---------------------------------------------------------------------------

DEFAULT_N_RECS = 10
TOP_MOVIES_N   = 100          # pool used for popularity-based fallback

# ---------------------------------------------------------------------------
# Flask
# ---------------------------------------------------------------------------

SECRET_KEY   = os.environ.get("SECRET_KEY", "cinemaiq-dev-secret-change-in-production")
MAX_CONTENT_LENGTH = 1 * 1024 * 1024  # 1 MB request cap
