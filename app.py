"""
CinemaIQ - Intelligent Movie Recommendation Engine
Main Flask application entry point.
"""

import logging
import os

from flask import Flask, jsonify, render_template, request

import config
from src.api.recommender_api import RecommenderAPI
from src.models.inference import RecommendationEngine

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["JSON_SORT_KEYS"] = False
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    # Initialise the recommendation engine (loads artefacts from disk)
    engine = RecommendationEngine()
    api    = RecommenderAPI(engine)

    # -----------------------------------------------------------------------
    # HTML routes
    # -----------------------------------------------------------------------

    @app.route("/")
    def index():
        """Landing page — search interface."""
        top_movies = engine.get_top_movies(n=12)
        return render_template("index.html", top_movies=top_movies)

    @app.route("/movie/<int:movie_id>")
    def movie_detail(movie_id: int):
        """Detail page for a single movie with its recommendations."""
        details = engine.get_movie_details(movie_id)
        if details is None:
            return render_template("404.html"), 404
        recs = engine.recommend_similar(movie_id, n=8)
        return render_template("detail.html", movie=details, recommendations=recs)

    # -----------------------------------------------------------------------
    # JSON / REST routes
    # -----------------------------------------------------------------------

    def _parse_positive_int(value, default: int, cap: int) -> int:
        """Parse a positive int within (0, cap], raising ValueError on bad input."""
        parsed = int(value) if value is not None else default
        if parsed <= 0:
            raise ValueError("must be a positive integer")
        return min(parsed, cap)

    @app.route("/api/search")
    def api_search():
        query = request.args.get("q", "").strip()
        try:
            limit = _parse_positive_int(request.args.get("limit"), default=10, cap=50)
        except ValueError:
            return jsonify({"error": "'limit' must be a positive integer"}), 400
        return jsonify(api.search_movies(query, limit))

    @app.route("/api/recommend/similar/<int:movie_id>")
    def api_similar(movie_id: int):
        try:
            n = _parse_positive_int(request.args.get("n"), default=10, cap=50)
        except ValueError:
            return jsonify({"error": "'n' must be a positive integer"}), 400
        return jsonify(api.similar_movies(movie_id, n))

    @app.route("/api/recommend/user", methods=["POST"])
    def api_user_recommend():
        """
        Body: { "ratings": [{"movie_id": 1, "rating": 4.5}, ...] }
        Returns personalised recommendations based on ad-hoc user ratings.
        """
        payload = request.get_json(force=True, silent=True) or {}
        ratings = payload.get("ratings", [])
        if not isinstance(ratings, list):
            return jsonify({"error": "'ratings' must be a list"}), 400
        try:
            n = _parse_positive_int(payload.get("n"), default=10, cap=50)
        except (ValueError, TypeError):
            return jsonify({"error": "'n' must be a positive integer"}), 400
        return jsonify(api.personalised_recommendations(ratings, n))

    @app.route("/api/stats")
    def api_stats():
        return jsonify(api.dataset_stats())

    # -----------------------------------------------------------------------
    # Error handlers
    # -----------------------------------------------------------------------

    @app.errorhandler(404)
    def not_found(_):
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Internal server error: %s", e)
        return jsonify({"error": "Internal server error"}), 500

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info("Starting CinemaIQ on http://0.0.0.0:%s  (debug=%s)", port, debug)
    app.run(host="0.0.0.0", port=port, debug=debug)
