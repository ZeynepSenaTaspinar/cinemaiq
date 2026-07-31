"""
src/models/train.py
===================
Training pipeline for CinemaIQ.

Stages
------
1. Load + pre-process raw data.
2. Engineer content features (TF-IDF) and compute item similarity.
3. Train an SVD collaborative-filtering model via the Surprise library.
4. Evaluate with 5-fold cross-validation (RMSE, MAE).
5. Persist all artefacts to disk.

Run directly:
    python -m src.models.train
"""

from __future__ import annotations

import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    MODELS_DIR,
    MOVIE_META_FILE,
    PROCESSED_DIR,
    SVD_LR_ALL,
    SVD_MODEL_FILE,
    SVD_N_EPOCHS,
    SVD_N_FACTORS,
    SVD_RANDOM_STATE,
    SVD_REG_ALL,
)
from src.data.loader import load_all
from src.data.preprocessor import preprocess
from src.models.features import (
    build_content_features,
    build_user_item_matrix,
    compute_item_similarity,
    save_features,
)

# Surprise is an optional but expected dependency
try:
    from surprise import SVD, Dataset, Reader
    from surprise.model_selection import cross_validate
    SURPRISE_AVAILABLE = True
except ImportError:
    SURPRISE_AVAILABLE = False
    logging.warning(
        "scikit-surprise not installed. CF model will be skipped. "
        "Install it with: pip install scikit-surprise"
    )

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Main training entry-point
# ---------------------------------------------------------------------------

def run_training_pipeline(evaluate: bool = True) -> None:
    """Execute the full training pipeline end-to-end."""
    t0 = time.perf_counter()
    logger.info("=" * 60)
    logger.info("CinemaIQ Training Pipeline — START")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load raw data
    # ------------------------------------------------------------------
    data    = load_all()
    ratings = data["ratings"]
    movies  = data["movies"]
    tags    = data["tags"]

    # ------------------------------------------------------------------
    # 2. Pre-process
    # ------------------------------------------------------------------
    ratings, movies = preprocess(ratings, movies, tags)

    # ------------------------------------------------------------------
    # 3. Content features
    # ------------------------------------------------------------------
    tfidf_matrix, movie_ids = build_content_features(movies)
    similarity              = compute_item_similarity(tfidf_matrix)

    # ------------------------------------------------------------------
    # 4. Collaborative filtering
    # ------------------------------------------------------------------
    _, user_enc, movie_enc = build_user_item_matrix(ratings, movies)

    if SURPRISE_AVAILABLE:
        svd_model = _train_svd(ratings, evaluate=evaluate)
    else:
        svd_model = None
        logger.warning("Skipping SVD training — scikit-surprise not available.")

    # ------------------------------------------------------------------
    # 5. Persist artefacts
    # ------------------------------------------------------------------
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save TF-IDF matrix, similarity, and movie encoder
    save_features(tfidf_matrix, similarity, movie_enc)

    # Save enriched movie metadata
    movies.to_parquet(MOVIE_META_FILE, index=False)
    logger.info("Movie metadata saved → %s", MOVIE_META_FILE)

    # Save SVD model
    if svd_model is not None:
        with open(SVD_MODEL_FILE, "wb") as fh:
            pickle.dump(svd_model, fh)
        logger.info("SVD model saved → %s", SVD_MODEL_FILE)

    elapsed = time.perf_counter() - t0
    logger.info("=" * 60)
    logger.info("Training complete in %.1f s", elapsed)
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# SVD training helpers
# ---------------------------------------------------------------------------

def _train_svd(ratings: pd.DataFrame, evaluate: bool = True):
    """
    Train an SVD matrix-factorisation model with the Surprise library.

    Parameters
    ----------
    ratings  : pd.DataFrame   with columns userId, movieId, rating
    evaluate : bool           if True, run 5-fold CV and log metrics

    Returns
    -------
    Trained SVD model (fitted on the full dataset).
    """
    logger.info("Preparing Surprise dataset…")
    reader  = Reader(rating_scale=(0.5, 5.0))
    dataset = Dataset.load_from_df(
        ratings[["userId", "movieId", "rating"]], reader
    )

    model = SVD(
        n_factors   = SVD_N_FACTORS,
        n_epochs    = SVD_N_EPOCHS,
        lr_all      = SVD_LR_ALL,
        reg_all     = SVD_REG_ALL,
        random_state= SVD_RANDOM_STATE,
        verbose     = False,
    )

    if evaluate:
        logger.info("Running 5-fold cross-validation…")
        cv_results = cross_validate(
            model, dataset, measures=["RMSE", "MAE"], cv=5, verbose=False
        )
        rmse_mean = np.mean(cv_results["test_rmse"])
        mae_mean  = np.mean(cv_results["test_mae"])
        logger.info("Cross-validation results:")
        logger.info("  RMSE = %.4f  (std=%.4f)", rmse_mean, np.std(cv_results["test_rmse"]))
        logger.info("  MAE  = %.4f  (std=%.4f)", mae_mean,  np.std(cv_results["test_mae"]))
        logger.info(
            "Interpretation: on average, predicted ratings deviate by "
            "~%.2f stars from the true rating.", rmse_mean
        )

    # Refit on full data
    logger.info("Fitting SVD on full dataset…")
    trainset = dataset.build_full_trainset()
    model.fit(trainset)
    logger.info("SVD training complete.")
    return model


# ---------------------------------------------------------------------------
# EDA helpers (called from the notebook / separately)
# ---------------------------------------------------------------------------

def eda_summary(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """Return a dict of key EDA statistics."""
    genre_counts = (
        movies.explode("genre_list")["genre_list"]
        .value_counts()
        .head(15)
        .to_dict()
    )
    return {
        "n_ratings":       len(ratings),
        "n_movies":        len(movies),
        "n_users":         ratings["userId"].nunique(),
        "rating_mean":     round(ratings["rating"].mean(), 3),
        "rating_std":      round(ratings["rating"].std(), 3),
        "sparsity_pct":    round(
            100 * (1 - len(ratings) / (ratings["userId"].nunique() * len(movies))), 4
        ),
        "top_genres":      genre_counts,
        "median_per_user": int(ratings.groupby("userId").size().median()),
        "median_per_movie":int(ratings.groupby("movieId").size().median()),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    )
    run_training_pipeline(evaluate=True)
