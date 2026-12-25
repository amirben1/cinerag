"""Text embedders. All return L2-normalised float32 vectors, so inner product = cosine.

- MiniLMEmbedder: sentence-transformers all-MiniLM-L6-v2 (384 dims), good on short texts.
- TfidfEmbedder: TF-IDF + truncated SVD (LSA). No download needed; used as a baseline
  in the evaluation and as a fallback.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class MiniLMEmbedder:
    name = "minilm"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, keep local
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "MiniLMEmbedder":
        return self  # pre-trained, nothing to fit

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 200,
                                 normalize_embeddings=True)
        return _normalise(vecs)

    def save(self, path: Path) -> None:
        pass  # the model is re-downloaded / loaded from the HF cache


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, n_components: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.6,
                                          ngram_range=(1, 2), sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        x = self.vectorizer.fit_transform(texts)
        n = min(self.svd.n_components, x.shape[1] - 1, x.shape[0] - 1)
        self.svd.n_components = max(2, n)
        self.svd.fit(x)
        return self

    def encode(self, texts: list[str], batch_size: int = 0) -> np.ndarray:
        return _normalise(self.svd.transform(self.vectorizer.transform(texts)))

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)


def make_embedder(kind: str, minilm_model: str, tfidf_path: Path | None = None, fitted: bool = False):
    """Create an embedder. With fitted=True, the TF-IDF model is loaded from disk."""
    if kind == "minilm":
        return MiniLMEmbedder(minilm_model)
    if kind == "tfidf":
        if fitted and tfidf_path and tfidf_path.exists():
            with open(tfidf_path, "rb") as f:
                return pickle.load(f)
        return TfidfEmbedder()
    raise ValueError(f"Unknown embedder: {kind!r} (use 'minilm' or 'tfidf')")


def save_meta(path: Path, kind: str, dim: int, n: int) -> None:
    path.write_text(json.dumps({"embedder": kind, "dim": dim, "n_items": n}, indent=2))


def load_meta(path: Path) -> dict:
    return json.loads(path.read_text())
