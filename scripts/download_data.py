"""Step 1 - download MovieLens (automatic) and check that TMDB 5000 is present.

TMDB 5000 needs a Kaggle account, so it is downloaded by hand:
https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
-> put tmdb_5000_movies.csv in data/raw/
"""
import io
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cinerag import config  # noqa: E402


def main() -> None:
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)

    if config.MOVIELENS_DIR.exists():
        print(f"[ok] MovieLens already in {config.MOVIELENS_DIR}")
    else:
        print(f"[..] Downloading {config.MOVIELENS_URL}")
        r = requests.get(config.MOVIELENS_URL, timeout=120)
        r.raise_for_status()
        zipfile.ZipFile(io.BytesIO(r.content)).extractall(config.DATA_RAW)
        print(f"[ok] MovieLens extracted to {config.MOVIELENS_DIR}")

    if config.TMDB_CSV.exists():
        print(f"[ok] TMDB found: {config.TMDB_CSV}")
    else:
        print("[!!] TMDB file missing. Download tmdb_5000_movies.csv from\n"
              "     https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata\n"
              f"     and put it in {config.DATA_RAW}")
        sys.exit(1)


if __name__ == "__main__":
    main()
