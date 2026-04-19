#!/usr/bin/env python3
"""
train_pipeline.py
=================
CLI entry-point for the training pipeline.

Usage
-----
    python train_pipeline.py            # train + evaluate
    python train_pipeline.py --no-eval  # skip cross-validation (faster)

The script:
1. Downloads MovieLens data if not present.
2. Pre-processes ratings, movies, and tags.
3. Builds TF-IDF content features + cosine similarity matrix.
4. Trains an SVD collaborative-filtering model.
5. Serialises all artefacts to disk.

After running, start the web app with:
    python app.py
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.models.train import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CinemaIQ recommendation models."
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip cross-validation to speed up training.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set logging verbosity (default: INFO).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("training.log", mode="w"),
        ],
    )

    run_training_pipeline(evaluate=not args.no_eval)


if __name__ == "__main__":
    main()
