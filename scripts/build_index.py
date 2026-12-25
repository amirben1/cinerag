"""Step 3 - embed every film document and build the FAISS index.

Usage:
    python scripts/build_index.py              # uses EMBEDDER from .env (default minilm)
    python scripts/build_index.py --embedder tfidf
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cinerag import config  # noqa: E402
from cinerag.data import load_corpus  # noqa: E402
from cinerag.embeddings import make_embedder, save_meta  # noqa: E402
from cinerag.index import VectorIndex  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", default=config.EMBEDDER, choices=["minilm", "tfidf"])
    args = parser.parse_args()

    df = load_corpus(config.CORPUS_PATH)
    docs = df["doc"].tolist()

    t0 = time.time()
    embedder = make_embedder(args.embedder, config.MINILM_MODEL).fit(docs)
    vectors = embedder.encode(docs)
    if args.embedder == "tfidf":
        embedder.save(config.TFIDF_PATH)

    np.save(config.EMBEDDINGS_PATH, vectors)
    VectorIndex.build(vectors).save(config.INDEX_PATH)
    save_meta(config.EMBED_META_PATH, args.embedder, vectors.shape[1], len(df))
    print(f"[ok] {len(df)} films embedded with {args.embedder} "
          f"({vectors.shape[1]} dims) in {time.time() - t0:.1f}s -> {config.INDEX_PATH}")


if __name__ == "__main__":
    main()
