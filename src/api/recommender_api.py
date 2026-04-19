"""
src/api/recommender_api.py
==========================
Thin adapter layer that converts raw engine output into clean API-ready
response dicts, and validates / sanitises incoming request data.

Keeps all Flask-specific code out of the ML layer.
"""

from __future__ import annotations

import logging
from typing import Any

from src.models.inference import RecommendationEngine

logger = logging.getLogger(__name__)


class RecommenderAPI:
    """Wraps RecommendationEngine with request validation and response shaping."""

    def __init__(self, engine: RecommendationEngine) -> None:
        self.engine = engine

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search_movies(self, query: str, limit: int = 10) -> dict:
        if not query or len(query) < 2:
            return {"results": [], "query": query, "count": 0}
        results = self.engine.search(query, limit=limit)
        return {"results": results, "query": query, "count": len(results)}

    # ------------------------------------------------------------------
    # Item-to-item similarity
    # ------------------------------------------------------------------

    def similar_movies(self, movie_id: int, n: int = 10) -> dict:
        details = self.engine.get_movie_details(movie_id)
        if details is None:
            return {"error": f"Movie {movie_id} not found", "recommendations": []}
        recs = self.engine.recommend_similar(movie_id, n=n)
        return {
            "source_movie":  details,
            "recommendations": recs,
            "count":           len(recs),
        }

    # ------------------------------------------------------------------
    # Personalised (ad-hoc user ratings)
    # ------------------------------------------------------------------

    def personalised_recommendations(
        self,
        ratings: list[dict[str, Any]],
        n: int = 10,
    ) -> dict:
        """
        Validate and forward ad-hoc user ratings to the engine.

        Expected input: [{"movie_id": int, "rating": float}, ...]
        """
        validated = []
        errors    = []
        for item in ratings:
            try:
                mid    = int(item["movie_id"])
                rating = float(item["rating"])
                if not (0.5 <= rating <= 5.0):
                    raise ValueError("Rating out of range [0.5, 5.0]")
                validated.append({"movie_id": mid, "rating": rating})
            except (KeyError, TypeError, ValueError) as exc:
                errors.append({"item": item, "error": str(exc)})

        if not validated:
            return {
                "recommendations": [],
                "errors":          errors,
                "count":           0,
                "message":         "No valid ratings provided.",
            }

        recs = self.engine.recommend_for_user(validated, n=n)
        return {
            "recommendations": recs,
            "input_count":     len(validated),
            "errors":          errors,
            "count":           len(recs),
        }

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def dataset_stats(self) -> dict:
        return self.engine.dataset_stats()
