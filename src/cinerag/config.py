"""Central configuration: paths, model names and scoring weights."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
MOVIELENS_DIR = DATA_RAW / "ml-latest-small"
TMDB_CSV = DATA_RAW / "tmdb_5000_movies.csv"  # downloaded manually from Kaggle

CORPUS_PATH = DATA_PROCESSED / "movies.pkl"
EMBEDDINGS_PATH = DATA_PROCESSED / "embeddings.npy"
INDEX_PATH = DATA_PROCESSED / "faiss.index"
EMBED_META_PATH = DATA_PROCESSED / "embedder.json"
TFIDF_PATH = DATA_PROCESSED / "tfidf.pkl"
LOG_PATH = DATA_PROCESSED / "sessions.jsonl"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBEDDER = os.getenv("EMBEDDER", "minilm")
# multilingual so that French requests match English synopses
MINILM_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Scoring weights (see scorer.py). They sum to 1 for readability.
W_QUERY = 0.45     # similarity between the request and the film
W_PROFILE = 0.35   # similarity between the user profile and the film
W_QUALITY = 0.20   # Bayesian average rating (popularity-aware quality)
DISLIKE_PENALTY = 0.30  # weight of the "disliked" centroid in the profile vector
N_CANDIDATES = 200      # how many films the retriever passes to the scorer
TOP_K = 5               # how many films are shown / sent to the LLM
