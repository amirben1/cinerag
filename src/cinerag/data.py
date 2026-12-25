"""Corpus construction: merge TMDB 5000 metadata with MovieLens links, tags and ratings.

Output: one row per film with clean metadata and a `doc` text field that is
embedded and later shown to the LLM as the retrieved context.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_names(raw: str, key: str = "name") -> list[str]:
    """TMDB stores lists as JSON strings: '[{"id": 28, "name": "Action"}]'."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        return [d[key] for d in json.loads(raw) if key in d]
    except (json.JSONDecodeError, TypeError):
        return []


def weighted_rating(avg: pd.Series, count: pd.Series, quantile: float = 0.60) -> pd.Series:
    """IMDb-style Bayesian average: pulls films with few votes toward the global mean.

    WR = v/(v+m) * R + m/(v+m) * C
    """
    c = avg.mean()
    m = count.quantile(quantile)
    return (count / (count + m)) * avg + (m / (count + m)) * c


def load_tmdb(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "tmdb_id": df["id"].astype(int),
        "title": df["title"].fillna(df.get("original_title", "")),
        "overview": df["overview"].fillna(""),
        "tagline": df.get("tagline", pd.Series([""] * len(df))).fillna(""),
        "genres": df["genres"].apply(_parse_names),
        "keywords": df["keywords"].apply(_parse_names),
        "countries": df["production_countries"].apply(lambda s: _parse_names(s, "name")),
        "language": df["original_language"].fillna(""),
        "runtime": pd.to_numeric(df.get("runtime"), errors="coerce"),
        "vote_average": pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0),
        "vote_count": pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int),
    })
    out["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year.astype("Int64")
    return out


def load_movielens(ml_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    links = pd.read_csv(ml_dir / "links.csv").dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)
    ratings = pd.read_csv(ml_dir / "ratings.csv")
    tags_path = ml_dir / "tags.csv"
    tags = pd.read_csv(tags_path) if tags_path.exists() else pd.DataFrame(columns=["movieId", "tag"])
    return links, ratings, tags


def build_doc(row: pd.Series) -> str:
    """Text that represents a film for embedding and for the LLM context."""
    parts = [f"{row['title']} ({row['year'] if pd.notna(row['year']) else 'n.d.'})."]
    if row["genres"]:
        parts.append("Genres: " + ", ".join(row["genres"]) + ".")
    if row["countries"]:
        parts.append("Country: " + ", ".join(row["countries"][:3]) + ".")
    if row["keywords"]:
        parts.append("Keywords: " + ", ".join(row["keywords"][:12]) + ".")
    if row["ml_tags"]:
        parts.append("User tags: " + ", ".join(row["ml_tags"][:10]) + ".")
    if row["tagline"]:
        parts.append(f"Tagline: {row['tagline']}")
    if row["overview"]:
        parts.append("Synopsis: " + row["overview"])
    return " ".join(parts)


def build_corpus(ml_dir: Path, tmdb_csv: Path, min_overview_chars: int = 20) -> pd.DataFrame:
    tmdb = load_tmdb(tmdb_csv)
    links, ratings, tags = load_movielens(ml_dir)

    # 1. Clean: drop films without a usable synopsis and duplicates.
    tmdb = tmdb[tmdb["overview"].str.len() >= min_overview_chars]
    tmdb = tmdb.drop_duplicates("tmdb_id")

    # 2. Link to MovieLens ids (needed for user histories and evaluation).
    tmdb = tmdb.merge(links[["movieId", "tmdbId"]], left_on="tmdb_id", right_on="tmdbId", how="left")
    tmdb = tmdb.drop(columns="tmdbId").rename(columns={"movieId": "movie_id"})
    tmdb = tmdb.drop_duplicates("tmdb_id")
    tmdb["movie_id"] = tmdb["movie_id"].astype("Int64")

    # 3. MovieLens user tags: most frequent tags per film, lower-cased.
    tags = tags.dropna(subset=["tag"]).copy()
    tags["tag"] = tags["tag"].astype(str).str.lower().str.strip()
    top_tags = (tags.groupby(["movieId", "tag"]).size().reset_index(name="n")
                .sort_values(["movieId", "n"], ascending=[True, False])
                .groupby("movieId")["tag"].apply(list))
    tmdb["ml_tags"] = tmdb["movie_id"].map(top_tags).apply(lambda v: v if isinstance(v, list) else [])

    # 4. MovieLens rating stats (shown to the user, not used for scoring).
    stats = ratings.groupby("movieId")["rating"].agg(ml_mean="mean", ml_count="count")
    tmdb = tmdb.join(stats, on="movie_id")
    tmdb["ml_count"] = tmdb["ml_count"].fillna(0).astype(int)

    # 5. Quality score in [0, 1] from the Bayesian TMDB average.
    wr = weighted_rating(tmdb["vote_average"], tmdb["vote_count"])
    tmdb["quality"] = ((wr - wr.min()) / (wr.max() - wr.min() + 1e-9)).round(4)

    tmdb = tmdb.reset_index(drop=True)
    tmdb["item_id"] = np.arange(len(tmdb))
    tmdb["doc"] = tmdb.apply(build_doc, axis=1)
    return tmdb


def load_corpus(path: Path) -> pd.DataFrame:
    return pd.read_pickle(path)
