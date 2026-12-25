"""Step 2 - merge TMDB + MovieLens into data/processed/movies.pkl."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cinerag import config  # noqa: E402
from cinerag.data import build_corpus  # noqa: E402


def main() -> None:
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df = build_corpus(config.MOVIELENS_DIR, config.TMDB_CSV)
    df.to_pickle(config.CORPUS_PATH)

    linked = df["movie_id"].notna().sum()
    print(f"[ok] {len(df)} films saved to {config.CORPUS_PATH}")
    print(f"     {linked} linked to MovieLens ({linked / len(df):.0%})")
    print(f"     average document length: {df['doc'].str.split().str.len().mean():.0f} words")
    print("\nExample document:\n" + df.loc[0, "doc"][:600])


if __name__ == "__main__":
    main()
