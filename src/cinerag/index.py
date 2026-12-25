"""FAISS vector index (exact inner-product search on normalised vectors = cosine)."""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class VectorIndex:
    def __init__(self, index: faiss.Index):
        self.index = index

    @classmethod
    def build(cls, vectors: np.ndarray) -> "VectorIndex":
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        index = faiss.IndexFlatIP(vectors.shape[1])  # ~5k films: exact search is instant
        index.add(vectors)
        return cls(index)

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        return cls(faiss.read_index(str(path)))

    def save(self, path: Path) -> None:
        faiss.write_index(self.index, str(path))

    @property
    def size(self) -> int:
        return self.index.ntotal

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (item_ids, cosine scores) of the k nearest films."""
        q = np.ascontiguousarray(query.reshape(1, -1), dtype="float32")
        k = min(k, self.size)
        scores, ids = self.index.search(q, k)
        return ids[0], scores[0]
