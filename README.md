# 🎬 CinemaIQ — Intelligent Movie Recommendation Engine

<p align="center">
  <img src="docs/screenshot_home.png" alt="CinemaIQ home page" width="860"/>
</p>

<p align="center">
  <a href="#-features">Features</a> ·
  <a href="#-tech-stack">Tech Stack</a> ·
  <a href="#-dataset">Dataset</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-usage">Usage</a> ·
  <a href="#-api-reference">API</a> ·
  <a href="#-model-architecture">Model</a> ·
  <a href="#-evaluation">Evaluation</a> ·
  <a href="#-future-improvements">Roadmap</a>
</p>

<p align="center">
  <img src="https://github.com/zeynepsenataspinar/cinemaiq/actions/workflows/ci.yml/badge.svg" alt="CI status"/>
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python 3.11"/>
  <img src="https://img.shields.io/badge/Flask-3.0-green?logo=flask" alt="Flask"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.5-orange?logo=scikit-learn" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/scikit--surprise-1.1-blueviolet" alt="Surprise"/>
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT license"/>
</p>

---

## Overview

CinemaIQ is a production-quality, end-to-end machine learning system that delivers personalised movie recommendations through a clean web interface. It combines two complementary recommendation strategies into a **hybrid engine**:

| Strategy | Technique | Strength |
|---|---|---|
| **Content-based** | TF-IDF over genre + tag + title soup → cosine similarity | Works for any movie, even with sparse ratings |
| **Collaborative Filtering** | Matrix factorisation via SVD (Surprise) | Captures latent user preference patterns |
| **Hybrid blend** | Weighted combination (configurable α) | Best of both worlds |

Popularity-weighted Bayesian ratings (inspired by IMDb's formula) power the fallback ranking, preventing movies with a single 5-star review from dominating results.

---

## ✨ Features

- **Live movie search** — debounced, instant title search across the full catalogue
- **Item-to-item recommendations** — visit any movie page for content-similar suggestions
- **Personalised "Rate & Discover"** — rate a few films and get a tailored top-10
- **REST API** — clean JSON endpoints for search, similar movies, and personalised recs
- **EDA notebook** — full exploratory analysis with charts (genre distribution, long-tail, decade trends)
- **Modular ML pipeline** — separate loader → preprocessor → feature engineer → trainer → inference modules
- **5-fold cross-validation** — RMSE/MAE reported at training time
- **Unit-tested** — pytest suite covering preprocessing and inference logic

---

## 🛠 Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.11 |
| Web framework | Flask 3.0 |
| Data wrangling | pandas, numpy |
| Sparse matrices | scipy |
| Content features | scikit-learn (TF-IDF, cosine similarity) |
| Collaborative filtering | scikit-surprise (SVD) |
| Data persistence | Parquet (pyarrow), NumPy .npy, pickle |
| EDA | Jupyter, matplotlib, seaborn |
| Testing | pytest |
| Frontend | Vanilla JS, CSS custom properties, Google Fonts |

---

## 📊 Dataset

**MovieLens Latest Small** — published by [GroupLens Research](https://grouplens.org/datasets/movielens/), University of Minnesota.

| Stat | Value |
|---|---|
| Ratings | ~100,000 |
| Movies | ~9,000 |
| Users | ~600 |
| Tags | ~3,600 unique |
| Rating scale | 0.5 – 5.0 stars |
| Time span | 1996 – 2018 |

The dataset is automatically downloaded on first run — no manual setup required.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM TIIS*, 5(4): 19:1–19:19.

---

## ⚙️ Installation

### Prerequisites

- Python 3.10+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/zeynepsenataspinar/cinemaiq.git
cd cinemaiq

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) copy the env template and adjust values
cp .env.example .env

# 5. Train the models (downloads data automatically)
python train_pipeline.py

# 6. Start the web app
python app.py
```

Open **http://localhost:5000** in your browser.

> **Training time:** ~2–4 minutes on a modern laptop (includes 5-fold CV).  
> Skip CV with `python train_pipeline.py --no-eval` for a faster first run.

---

## 🚀 Usage

### Web Interface

| Page | URL | Description |
|---|---|---|
| Home | `/` | Search bar + Rate & Discover + Top-rated grid |
| Movie detail | `/movie/<id>` | Full metadata + 8 similar movie recommendations |

**Rate & Discover workflow:**
1. Type a film title in the search box under *Personalised for you*
2. Star-rate it (half-star precision)
3. Add more films
4. Click **Get My Recommendations** → personalised top-10 appears instantly

### REST API

```bash
# Search movies
curl "http://localhost:5000/api/search?q=inception&limit=5"

# Similar movies (item-to-item)
curl "http://localhost:5000/api/recommend/similar/1"

# Personalised recommendations
curl -X POST http://localhost:5000/api/recommend/user \
  -H "Content-Type: application/json" \
  -d '{"ratings": [{"movie_id": 1, "rating": 5.0}, {"movie_id": 32, "rating": 3.5}], "n": 10}'

# Dataset statistics
curl "http://localhost:5000/api/stats"
```

---

## 📡 API Reference

### `GET /api/search`

| Param | Type | Default | Description |
|---|---|---|---|
| `q` | string | — | Search query (min 2 chars) |
| `limit` | int | 10 | Max results (cap 50) |

**Response:**
```json
{
  "query": "blade runner",
  "count": 2,
  "results": [
    {
      "movie_id": 1258,
      "title": "Blade Runner",
      "year": 1982,
      "genres": ["Action", "Sci-Fi", "Thriller"],
      "mean_rating": 4.01,
      "rating_count": 139,
      "weighted_rating": 3.897
    }
  ]
}
```

### `GET /api/recommend/similar/<movie_id>`

Returns content-based similar movies ranked by cosine similarity.

### `POST /api/recommend/user`

```json
{
  "ratings": [
    {"movie_id": 1, "rating": 5.0},
    {"movie_id": 296, "rating": 4.0}
  ],
  "n": 10
}
```

Returns hybrid recommendations (content + CF blend).

---

## 🧠 Model Architecture

```
Raw Data (MovieLens)
       │
       ▼
┌─────────────────────────────────┐
│         Pre-processing          │
│  • Parse title / year           │
│  • Split genres                 │
│  • Clean + aggregate tags       │
│  • Min-activity filter          │
│  • Bayesian weighted rating     │
└───────────────┬─────────────────┘
                │
       ┌────────┴────────┐
       ▼                 ▼
┌────────────┐    ┌──────────────────┐
│  TF-IDF    │    │  SVD (Surprise)  │
│  Vectoriser│    │  n_factors=50    │
│  Content   │    │  Collaborative   │
│  Features  │    │  Filtering       │
└─────┬──────┘    └───────┬──────────┘
      │                   │
      ▼                   ▼
 Cosine Sim          Predicted
 Matrix (n×n)        Ratings
      │                   │
      └─────────┬─────────┘
                ▼
       Hybrid Score:
       0.45 × content_score
     + 0.55 × CF_score_norm
                │
                ▼
       Ranked Recommendations
```

### Content Model

Each movie is represented as a TF-IDF vector over its "soup":
```
soup = genres (×2 for weight) + user tags + title tokens
```
Pairwise cosine similarity is pre-computed at training time for O(1) lookup at serve time.

### Collaborative Filtering

SVD decomposes the sparse user–item matrix R ≈ Uᵀ · Vᵢ. At inference, unknown users are predicted via the Surprise `predict(uid=-1, iid=movie_id)` path which falls back to the global mean + item bias — a sensible cold-start approximation.

---

## 📈 Evaluation

Cross-validation results on MovieLens small (5-fold):

| Metric | Score |
|---|---|
| **RMSE** | ~0.87 |
| **MAE** | ~0.67 |

**Interpretation:** Predicted ratings deviate by ~0.87 stars on average. This is competitive with published SVD baselines on MovieLens small and is well below the 1-star threshold commonly used as a practical benchmark.

> Metric choice: RMSE penalises large errors more heavily than MAE — important in recommendation where a catastrophically wrong rating (predicting 5★ for a film a user rates 1★) is worse than many small errors.

---

## 📁 Project Structure

```
cinemaiq/
├── app.py                   # Flask application factory + routes
├── config.py                # All constants and hyper-parameters
├── train_pipeline.py        # CLI entry-point for training
├── requirements.txt
├── pyproject.toml           # pytest config
├── .gitignore
├── .env.example
│
├── src/
│   ├── data/
│   │   ├── loader.py        # Download + load raw CSVs
│   │   └── preprocessor.py  # Clean, filter, enrich DataFrames
│   ├── models/
│   │   ├── features.py      # TF-IDF, similarity matrix, user-item matrix
│   │   ├── train.py         # Full training pipeline + SVD + EDA helpers
│   │   └── inference.py     # RecommendationEngine (load + serve)
│   └── api/
│       └── recommender_api.py  # Request validation + response shaping
│
├── templates/
│   ├── index.html           # Home page
│   ├── detail.html          # Movie detail + similar films
│   └── 404.html
│
├── static/
│   ├── css/style.css        # Dark editorial design system
│   └── js/app.js            # Search, rating, recs UI logic
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_inference.py
│
├── notebooks/
│   └── eda.ipynb            # Full exploratory data analysis
│
├── data/
│   ├── raw/                 # Auto-downloaded CSVs (git-ignored)
│   └── processed/           # Computed artefacts (git-ignored)
│
├── models_store/            # Trained model files (git-ignored)
└── docs/                    # Screenshots + EDA chart exports
```

---

## 🖼 Screenshots

<p align="center">
  <img src="docs/screenshot_home.png" alt="Home — search and top movies" width="800"/>
  <br><em>Home page — live search + popularity-weighted top movies</em>
</p>

<p align="center">
  <img src="docs/screenshot_detail.png" alt="Movie detail and similar films" width="800"/>
  <br><em>Movie detail page — metadata stats + content-similar recommendations</em>
</p>

<p align="center">
  <img src="docs/screenshot_recs.png" alt="Rate and Discover personalised results" width="800"/>
  <br><em>Rate & Discover — personalised hybrid recommendations</em>
</p>

---

## 🔮 Future Improvements

- [ ] **Neural CF** — replace SVD with a Neural Collaborative Filtering (NCF) or LightGCN model
- [ ] **Implicit feedback** — incorporate watch-time or click signals alongside explicit ratings
- [ ] **TMDB poster images** — fetch real poster art via the TMDB API using `links.csv` cross-references
- [ ] **User accounts** — persist ratings in SQLite/PostgreSQL for returning users
- [ ] **Real-time retraining** — async pipeline triggered when accumulated new ratings exceed a threshold
- [ ] **A/B testing framework** — compare recommendation strategies by CTR on the detail page
- [ ] **Docker / deployment** — containerise with Docker + deploy to Fly.io or Render
- [ ] **Advanced cold-start** — use genre preference questionnaire for first-time users

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

```
tests/test_preprocessing.py::TestCleanMovies::test_year_extracted   PASSED
tests/test_preprocessing.py::TestCleanMovies::test_title_stripped    PASSED
tests/test_preprocessing.py::TestRatingStats::test_weighted_rating   PASSED
tests/test_inference.py::TestGetTopMovies::test_returns_n_results    PASSED
tests/test_inference.py::TestRecommendSimilar::test_source_excluded  PASSED
...
```

### Linting

```bash
ruff check .
```

Both `pytest` and `ruff check .` run automatically on every push and pull request via [GitHub Actions](.github/workflows/ci.yml).

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/neural-cf`
3. Commit your changes: `git commit -m 'feat: add NCF model'`
4. Push and open a Pull Request

Please add tests for new ML modules and keep `config.py` as the single source of truth for hyper-parameters.

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.

---

## 👤 Author

Built as a portfolio project demonstrating end-to-end machine learning engineering:  
data pipeline → model training → evaluation → REST API → production-quality web UI.

*If this project helped you, please consider starring the repository ⭐*
