"""
CinemaIQ - Intelligent Movie Recommendation Engine
Main Flask application entry point.
"""

import os
import logging
from flask import Flask, render_template, request, jsonify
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

    @app.route("/api/search")
    def api_search():
        query = request.args.get("q", "").strip()
        limit = min(int(request.args.get("limit", 10)), 50)
        return jsonify(api.search_movies(query, limit))

    @app.route("/api/recommend/similar/<int:movie_id>")
    def api_similar(movie_id: int):
        n = min(int(request.args.get("n", 10)), 50)
        return jsonify(api.similar_movies(movie_id, n))

    @app.route("/api/recommend/user", methods=["POST"])
    def api_user_recommend():
        """
        Body: { "ratings": [{"movie_id": 1, "rating": 4.5}, ...] }
        Returns personalised recommendations based on ad-hoc user ratings.
        """
        payload = request.get_json(force=True, silent=True) or {}
        ratings = payload.get("ratings", [])
        n       = min(int(payload.get("n", 10)), 50)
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
