"""
src/models/inference.py
=======================
RecommendationEngine — the single object the Flask app interacts with.

It loads all pre-trained artefacts once at startup and exposes clean
high-level methods:

* recommend_similar(movie_id, n)   — content-based item-to-item
* recommend_for_user(ratings, n)   — hybrid (content + CF)
* get_top_movies(n)                — popularity-weighted fallback
* search(query, limit)             — full-text search over titles
* get_movie_details(movie_id)      — single-movie metadata dict
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    MOVIE_META_FILE, SVD_MODEL_FILE, SIMILARITY_FILE,
    ENCODER_FILE, W_CONTENT, W_CF, DEFAULT_N_RECS, TOP_MOVIES_N,
)

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    Loads all artefacts from disk and provides recommendation methods.

    The engine gracefully degrades:
    - If the SVD model is unavailable → pure content-based recommendations.
    - If neither model is available → popularity-based fallback.
    """

    # ------------------------------------------------------------------
    # Construction / loading
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        self._movies:     Optional[pd.DataFrame] = None
        self._sim:        Optional[np.ndarray]   = None
        self._svd:        Optional[object]       = None
        self._movie_enc:  Optional[object]       = None
        self._id_to_idx:  dict[int, int]         = {}
        self._loaded:     bool                   = False

        self._load_artefacts()

    def _load_artefacts(self) -> None:
        """Load all persisted artefacts; set flags for graceful degradation."""
        try:
            self._movies = pd.read_parquet(MOVIE_META_FILE)
            self._id_to_idx = {
                int(mid): idx
                for idx, mid in enumerate(self._movies["movieId"].values)
            }
            logger.info("Movie metadata loaded — %d movies", len(self._movies))
        except FileNotFoundError:
            logger.error(
                "Movie metadata not found at %s. "
                "Run `python -m src.models.train` first.",
                MOVIE_META_FILE,
            )
            return

        sim_path = Path(str(SIMILARITY_FILE).replace(".npz", ".npy"))
        try:
            self._sim = np.load(str(sim_path))
            logger.info("Similarity matrix loaded — shape %s", self._sim.shape)
        except FileNotFoundError:
            logger.warning("Similarity matrix not found — content recs unavailable.")

        try:
            with open(SVD_MODEL_FILE, "rb") as fh:
                self._svd = pickle.load(fh)
            with open(ENCODER_FILE, "rb") as fh:
                self._movie_enc = pickle.load(fh)
            logger.info("SVD model + encoder loaded.")
        except FileNotFoundError:
            logger.warning("SVD model not found — CF component unavailable.")

        self._loaded = True

    # ------------------------------------------------------------------
    # Public recommendation methods
    # ------------------------------------------------------------------

    def recommend_similar(self, movie_id: int, n: int = DEFAULT_N_RECS) -> list[dict]:
        """
        Content-based item-to-item recommendations.

        Uses cosine similarity over the TF-IDF movie-soup vectors.

        Parameters
        ----------
        movie_id : int   MovieLens movie ID
        n        : int   Number of recommendations to return

        Returns
        -------
        list of movie-dict (same schema as _movie_to_dict)
        """
        if self._sim is None or movie_id not in self._id_to_idx:
            return self.get_top_movies(n)

        idx   = self._id_to_idx[movie_id]
        scores = self._sim[idx]

        # Argsort descending, skip the movie itself (score=1.0)
        ranked = np.argsort(scores)[::-1]
        ranked = ranked[ranked != idx][:n * 3]  # over-fetch for filtering

        results = []
        for r_idx in ranked:
            mid = int(self._movies.iloc[r_idx]["movieId"])
            results.append({
                "movie":          self._movie_to_dict(self._movies.iloc[r_idx]),
                "content_score":  float(scores[r_idx]),
            })
            if len(results) == n:
                break

        return [item["movie"] for item in results]

    def recommend_for_user(
        self,
        user_ratings: list[dict],   # [{"movie_id": int, "rating": float}, ...]
        n: int = DEFAULT_N_RECS,
    ) -> list[dict]:
        """
        Hybrid personalised recommendations.

        Blends:
        * Content score  — aggregated cosine similarity to liked movies
        * CF score       — SVD predicted rating for each candidate

        Parameters
        ----------
        user_ratings : list of {"movie_id": int, "rating": float}
        n            : int

        Returns
        -------
        list of movie-dict, ranked by blended score
        """
        if self._movies is None:
            return []

        rated_ids = {int(r["movie_id"]) for r in user_ratings}

        # --- Content component -------------------------------------------------
        content_scores = self._aggregate_content_scores(user_ratings)

        # --- CF component ------------------------------------------------------
        cf_scores = self._svd_scores_for_candidates(
            user_ratings, list(content_scores.keys())
        ) if self._svd is not None else {}

        # --- Blend & rank ------------------------------------------------------
        candidates = []
        for mid, c_score in content_scores.items():
            if mid in rated_ids:
                continue
            cf = cf_scores.get(mid, 0.0)
            # Normalise CF score to [0, 1] from [0.5, 5.0]
            cf_norm = (cf - 0.5) / 4.5 if cf > 0 else 0.0
            blended  = W_CONTENT * c_score + W_CF * cf_norm
            candidates.append((mid, blended))

        candidates.sort(key=lambda x: x[1], reverse=True)

        results = []
        for mid, _ in candidates[:n]:
            row = self._movies[self._movies["movieId"] == mid]
            if not row.empty:
                results.append(self._movie_to_dict(row.iloc[0]))

        return results or self.get_top_movies(n)

    def get_top_movies(self, n: int = TOP_MOVIES_N) -> list[dict]:
        """Return the top-n movies by Bayesian weighted rating."""
        if self._movies is None:
            return []
        top = self._movies.nlargest(n, "weighted_rating")
        return [self._movie_to_dict(row) for _, row in top.iterrows()]

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """Full-text title search (case-insensitive substring)."""
        if self._movies is None or not query:
            return []
        mask  = self._movies["title"].str.contains(query, case=False, na=False, regex=False)
        found = self._movies[mask].nlargest(limit, "weighted_rating")
        return [self._movie_to_dict(row) for _, row in found.iterrows()]

    def get_movie_details(self, movie_id: int) -> Optional[dict]:
        """Return full metadata dict for a single movie, or None."""
        if self._movies is None:
            return None
        row = self._movies[self._movies["movieId"] == movie_id]
        if row.empty:
            return None
        return self._movie_to_dict(row.iloc[0])

    def dataset_stats(self) -> dict:
        """High-level statistics about the loaded dataset."""
        if self._movies is None:
            return {}
        return {
            "n_movies":     int(len(self._movies)),
            "svd_available": self._svd is not None,
            "top_genres":   (
                self._movies.explode("genre_list")["genre_list"]
                .value_counts().head(10).to_dict()
            ),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _aggregate_content_scores(
        self,
        user_ratings: list[dict],
    ) -> dict[int, float]:
        """
        For every un-rated candidate movie, compute a weighted average of
        cosine similarities to movies the user liked (rating ≥ 3.5).
        """
        if self._sim is None:
            return {}

        liked = [
            r for r in user_ratings
            if float(r.get("rating", 0)) >= 3.5 and r["movie_id"] in self._id_to_idx
        ]
        if not liked:
            # Fall back to all rated movies if nothing is highly rated
            liked = [r for r in user_ratings if r["movie_id"] in self._id_to_idx]
        if not liked:
            return {}

        # Weighted sum of row similarity vectors
        weights = np.array([float(r.get("rating", 3.5)) for r in liked])
        weights /= weights.sum()

        agg = np.zeros(len(self._movies), dtype=np.float32)
        for r, w in zip(liked, weights):
            idx = self._id_to_idx[r["movie_id"]]
            agg += w * self._sim[idx]

        # Map back to movie_id
        return {
            int(self._movies.iloc[i]["movieId"]): float(agg[i])
            for i in range(len(agg))
        }

    def _svd_scores_for_candidates(
        self,
        user_ratings: list[dict],
        candidate_ids: list[int],
    ) -> dict[int, float]:
        """
        Use the SVD model to estimate ratings for each candidate.

        We use a synthetic user ID (-1) — Surprise models accept unknown
        users via the `predict` method which falls back to the global mean.
        This gives a reasonable CF prior even for new users.
        """
        if self._svd is None or not candidate_ids:
            return {}

        scores = {}
        for mid in candidate_ids:
            try:
                pred = self._svd.predict(uid=-1, iid=mid)
                scores[mid] = pred.est
            except Exception:
                pass
        return scores

    @staticmethod
    def _movie_to_dict(row: pd.Series) -> dict:
        """Serialise a movie row to a plain dict safe for JSON."""
        genre_list = row.get("genre_list", [])
        if not isinstance(genre_list, list):
            genre_list = []
        return {
            "movie_id":      int(row["movieId"]),
            "title":         str(row["title"]),
            "year":          int(row["year"]) if pd.notna(row.get("year")) else None,
            "genres":        genre_list,
            "mean_rating":   float(row.get("mean_rating", 0.0)),
            "rating_count":  int(row.get("rating_count", 0)),
            "weighted_rating": float(row.get("weighted_rating", 0.0)),
        }
