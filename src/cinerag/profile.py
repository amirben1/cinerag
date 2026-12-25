"""Dynamic user profile.

The profile keeps the films the user liked / disliked and the genres they prefer or avoid.
Its vector is   p = normalise( mean(liked) - lambda * mean(disliked) )
so it moves toward liked films and away from disliked ones after every feedback.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


@dataclass
class UserProfile:
    name: str = "guest"
    liked: list[int] = field(default_factory=list)      # item_ids
    disliked: list[int] = field(default_factory=list)   # item_ids
    liked_genres: list[str] = field(default_factory=list)
    disliked_genres: list[str] = field(default_factory=list)

    # ---------- feedback ----------
    def like(self, item_id: int) -> None:
        item_id = int(item_id)
        if item_id in self.disliked:
            self.disliked.remove(item_id)
        if item_id not in self.liked:
            self.liked.append(item_id)

    def dislike(self, item_id: int) -> None:
        item_id = int(item_id)
        if item_id in self.liked:
            self.liked.remove(item_id)
        if item_id not in self.disliked:
            self.disliked.append(item_id)

    def add_genre_preference(self, genre: str, positive: bool = True) -> None:
        target, other = (self.liked_genres, self.disliked_genres) if positive else \
                        (self.disliked_genres, self.liked_genres)
        if genre in other:
            other.remove(genre)
        if genre not in target:
            target.append(genre)

    @property
    def seen(self) -> set[int]:
        return set(self.liked) | set(self.disliked)

    @property
    def is_empty(self) -> bool:
        return not (self.liked or self.disliked or self.liked_genres)

    # ---------- vector ----------
    def vector(self, embeddings: np.ndarray, dislike_penalty: float) -> np.ndarray | None:
        if not self.liked and not self.disliked:
            return None
        dim = embeddings.shape[1]
        pos = embeddings[self.liked].mean(axis=0) if self.liked else np.zeros(dim, "float32")
        neg = embeddings[self.disliked].mean(axis=0) if self.disliked else np.zeros(dim, "float32")
        v = pos - dislike_penalty * neg
        n = np.linalg.norm(v)
        return (v / n).astype("float32") if n > 1e-9 else None

    # ---------- explanation helpers ----------
    def top_genres(self, corpus: pd.DataFrame, k: int = 3) -> list[str]:
        """Genres that appear most in liked films, plus explicitly liked genres."""
        counts = Counter(g for i in self.liked for g in corpus.at[i, "genres"])
        for g in self.liked_genres:
            counts[g] += 3
        return [g for g, _ in counts.most_common(k)]

    def summary(self, corpus: pd.DataFrame) -> str:
        """Short natural-language description given to the LLM."""
        liked = [corpus.at[i, "title"] for i in self.liked[-8:]]
        disliked = [corpus.at[i, "title"] for i in self.disliked[-5:]]
        parts = []
        if liked:
            parts.append("Liked films: " + "; ".join(liked) + ".")
        if disliked:
            parts.append("Disliked films: " + "; ".join(disliked) + ".")
        top = self.top_genres(corpus)
        if top:
            parts.append("Favourite genres: " + ", ".join(top) + ".")
        if self.disliked_genres:
            parts.append("Genres to avoid: " + ", ".join(self.disliked_genres) + ".")
        return " ".join(parts) or "New user, no history yet."

    # ---------- persistence ----------
    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "UserProfile":
        return cls(**json.loads(s))


def profile_from_movielens(user_id: int, ratings: pd.DataFrame, corpus: pd.DataFrame,
                           like_min: float = 4.0, dislike_max: float = 2.0) -> UserProfile:
    """Simulated history: a real MovieLens user's ratings become likes / dislikes."""
    mid_to_item = dict(zip(corpus["movie_id"].dropna().astype(int), corpus.loc[corpus["movie_id"].notna(), "item_id"]))
    r = ratings[ratings["userId"] == user_id].sort_values("timestamp")
    r = r[r["movieId"].isin(mid_to_item)]
    profile = UserProfile(name=f"movielens_user_{user_id}")
    for mid, rating in zip(r["movieId"], r["rating"]):
        if rating >= like_min:
            profile.like(mid_to_item[mid])
        elif rating <= dislike_max:
            profile.dislike(mid_to_item[mid])
    return profile
