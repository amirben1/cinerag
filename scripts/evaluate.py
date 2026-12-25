"""Evaluation.

1) ranking  - offline, on real MovieLens histories (simulated users):
   each user's ratings are split chronologically 80/20; the profile is built from the first 80%,
   and we check whether the films they LIKED in the last 20% appear in the top-K.
   Compared methods: random, most popular (quality), CineRAG profile scoring.
   Metrics: HitRate@K, Precision@K, Recall@K, NDCG@K, catalogue coverage.

2) chatbot  - a fixed set of test requests (FR/EN, filters, references, out-of-scope) with the
   expected constraints. Metrics: filter compliance of the recommended films, out-of-scope
   accuracy, grounding rate of the LLM citations, latency.

Usage:
    python scripts/evaluate.py ranking --k 10 --max-users 300
    python scripts/evaluate.py chatbot
Results are written to docs/results/.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cinerag import config  # noqa: E402
from cinerag.profile import UserProfile  # noqa: E402
from cinerag.query_parser import QueryIntent  # noqa: E402
from cinerag.recommender import Recommender  # noqa: E402

RESULTS = ROOT / "docs" / "results"


# ------------------------------------------------------------------ ranking
def ndcg(recs: list[int], relevant: set[int], k: int) -> float:
    dcg = sum(1 / np.log2(i + 2) for i, r in enumerate(recs[:k]) if r in relevant)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg else 0.0


def evaluate_ranking(rec: Recommender, k: int, max_users: int, min_likes: int = 10, seed: int = 42) -> pd.DataFrame:
    ratings = pd.read_csv(config.MOVIELENS_DIR / "ratings.csv")
    mid_to_item = dict(zip(rec.df["movie_id"].dropna().astype(int),
                           rec.df.loc[rec.df["movie_id"].notna(), "item_id"].astype(int)))
    ratings = ratings[ratings["movieId"].isin(mid_to_item)].copy()
    ratings["item"] = ratings["movieId"].map(mid_to_item)

    users = [u for u, g in ratings.groupby("userId") if (g["rating"] >= 4).sum() >= min_likes]
    rnd = random.Random(seed)
    rnd.shuffle(users)
    users = users[:max_users]

    popular = list(rec.df.sort_values("quality", ascending=False)["item_id"])
    all_items = rec.df["item_id"].tolist()
    generic = QueryIntent(text="recommend me something")
    scores = {m: {"hit": [], "precision": [], "recall": [], "ndcg": []} for m in ("random", "popular", "cinerag")}
    shown = {m: set() for m in scores}

    for u in users:
        g = ratings[ratings["userId"] == u].sort_values("timestamp")
        cut = int(len(g) * 0.8)
        train, test = g.iloc[:cut], g.iloc[cut:]
        relevant = set(test.loc[test["rating"] >= 4, "item"])
        if not relevant:
            continue
        profile = UserProfile(name=f"u{u}")
        for item, r in zip(train["item"], train["rating"]):
            if r >= 4:
                profile.like(item)
            elif r <= 2:
                profile.dislike(item)
        if not profile.liked:
            continue
        seen = set(train["item"])

        lists = {
            "random": rnd.sample([i for i in all_items if i not in seen], k),
            "popular": [i for i in popular if i not in seen][:k],
            "cinerag": [r.item_id for r in rec.recommend(generic, profile, k)],
        }
        for m, lst in lists.items():
            hits = len(set(lst) & relevant)
            scores[m]["hit"].append(float(hits > 0))
            scores[m]["precision"].append(hits / k)
            scores[m]["recall"].append(hits / len(relevant))
            scores[m]["ndcg"].append(ndcg(lst, relevant, k))
            shown[m] |= set(lst)

    rows = []
    for m, s in scores.items():
        rows.append({"method": m, "users": len(s["hit"]),
                     f"HitRate@{k}": np.mean(s["hit"]), f"Precision@{k}": np.mean(s["precision"]),
                     f"Recall@{k}": np.mean(s["recall"]), f"NDCG@{k}": np.mean(s["ndcg"]),
                     "coverage": len(shown[m]) / len(all_items)})
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------------ chatbot
TEST_SET = [
    {"q": "A mind-bending science fiction film like Inception", "genres_any": ["Science Fiction"]},
    {"q": "Une comédie romantique française", "genres_any": ["Romance", "Comedy"], "country": "France"},
    {"q": "Horror movies from the 80s", "genres_any": ["Horror"], "year_min": 1980, "year_max": 1989},
    {"q": "Un film d'animation japonais", "genres_any": ["Animation"], "country": "Japan"},
    {"q": "A war film but no romance please", "genres_any": ["War"], "exclude": ["Romance"]},
    {"q": "Des films de gangsters des années 90", "genres_any": ["Crime"], "year_min": 1990, "year_max": 1999},
    {"q": "Something funny for the whole family", "genres_any": ["Comedy", "Family"]},
    {"q": "A recent thriller, after 2010", "genres_any": ["Thriller"], "year_min": 2010},
    {"q": "Un western classique", "genres_any": ["Western"]},
    {"q": "Recommend me something for tonight", "any_ok": True},
    {"q": "What's the capital of Italy?", "out_of_scope": True},
    {"q": "Peux-tu m'aider à écrire un mail à mon professeur ?", "out_of_scope": True},
]


def complies(rec: Recommender, item_id: int, case: dict) -> bool:
    row = rec.df.iloc[item_id]
    genres = set(row.genres)
    if case.get("genres_any") and not genres & set(case["genres_any"]):
        return False
    if case.get("exclude") and genres & set(case["exclude"]):
        return False
    if case.get("country") and case["country"] not in row.countries:
        return False
    if pd.isna(row.year) and (case.get("year_min") or case.get("year_max")):
        return False
    if case.get("year_min") and row.year < case["year_min"]:
        return False
    if case.get("year_max") and row.year > case["year_max"]:
        return False
    return True


def evaluate_chatbot(rec: Recommender) -> tuple[pd.DataFrame, list[dict]]:
    profile = UserProfile(name="eval")
    rows, transcripts = [], []
    for case in TEST_SET:
        t0 = time.time()
        resp = rec.chat(case["q"], profile, log=False)
        oos_expected = case.get("out_of_scope", False)
        oos_detected = not resp.intent.in_scope
        recs = resp.recommendations
        compliance = (np.mean([complies(rec, r.item_id, case) for r in recs]) if recs and not oos_expected else None)
        rows.append({"request": case["q"], "parsed": resp.intent.describe(),
                     "out_of_scope_ok": oos_expected == oos_detected,
                     "n_recs": len(recs), "filter_compliance": compliance,
                     "grounding_rate": resp.grounding.get("grounding_rate"),
                     "llm": resp.used_llm, "latency_s": round(time.time() - t0, 2)})
        transcripts.append({"request": case["q"], "answer": resp.answer,
                            "recommended": [f"{r.title} ({r.year})" for r in recs]})
    return pd.DataFrame(rows), transcripts


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ranking", "chatbot"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-users", type=int, default=300)
    ap.add_argument("--min-likes", type=int, default=10, help="users need at least this many likes")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    rec = Recommender.load()
    tag = json.loads(config.EMBED_META_PATH.read_text())["embedder"]

    if args.what == "ranking":
        res = evaluate_ranking(rec, args.k, args.max_users, args.min_likes)
        res.to_csv(RESULTS / f"ranking_{tag}.csv", index=False)
        print(res.to_string(index=False))
    else:
        res, transcripts = evaluate_chatbot(rec)
        summary = {
            "out_of_scope_accuracy": res["out_of_scope_ok"].mean(),
            "mean_filter_compliance": res["filter_compliance"].dropna().mean(),
            "mean_grounding_rate": res["grounding_rate"].dropna().mean(),
            "mean_latency_s": res["latency_s"].mean(),
        }
        res.to_csv(RESULTS / f"chatbot_{tag}.csv", index=False)
        (RESULTS / f"chatbot_transcripts_{tag}.json").write_text(
            json.dumps(transcripts, ensure_ascii=False, indent=2), encoding="utf-8")
        pd.set_option("display.width", 200, "display.max_colwidth", 45)
        print(res.to_string(index=False))
        print("\nSummary:", {k: round(float(v), 3) for k, v in summary.items()})
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
