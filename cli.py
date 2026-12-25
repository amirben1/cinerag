"""Command-line chat (no browser needed).

    python cli.py                 # new user
    python cli.py --ml-user 42    # start from a MovieLens user's history

Commands inside the chat:  /like <id>   /dislike <id>   /profile   /quit
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cinerag import config  # noqa: E402
from cinerag.profile import UserProfile, profile_from_movielens  # noqa: E402
from cinerag.recommender import Recommender  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml-user", type=int)
    args = ap.parse_args()

    rec = Recommender.load()
    profile = UserProfile()
    if args.ml_user:
        profile = profile_from_movielens(args.ml_user, pd.read_csv(config.MOVIELENS_DIR / "ratings.csv"), rec.df)
    print(f"CineRAG ({'Groq ' + rec.llm.model if rec.llm.available else 'offline mode'})")
    print(profile.summary(rec.df))
    print("Type a request, or /like <id>, /dislike <id>, /profile, /quit\n")

    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/profile":
            print(profile.summary(rec.df))
            continue
        if msg.startswith(("/like", "/dislike")):
            try:
                item = int(msg.split()[1].lstrip("#"))
                (profile.like if msg.startswith("/like") else profile.dislike)(item)
                print(f"ok: {rec.df.at[item, 'title']}")
            except (IndexError, ValueError, KeyError):
                print("usage: /like 123")
            continue
        resp = rec.chat(msg, profile)
        print("\nbot> " + resp.answer)
        print(f"     [filters: {resp.intent.describe()} | grounded {resp.grounding.get('grounded', 0)}/"
              f"{resp.grounding.get('cited', 0)} | {resp.latency_s}s]\n")


if __name__ == "__main__":
    main()
