"""Builds a tiny synthetic TMDB + MovieLens dataset with the real file formats (for tests)."""
import json
import random
from pathlib import Path

import pandas as pd

THEMES = {
    "space": (["Science Fiction", "Adventure"], ["space", "astronaut", "planet", "alien"],
              "A crew of astronauts travels to a distant planet to save humanity from extinction."),
    "heist": (["Crime", "Thriller"], ["heist", "bank robbery", "thief", "police"],
              "A team of skilled thieves plans an impossible bank robbery under police pressure."),
    "romance": (["Romance", "Comedy"], ["love", "wedding", "friendship", "paris"],
                "Two strangers fall in love in Paris during a chaotic wedding weekend."),
    "horror": (["Horror", "Mystery"], ["ghost", "haunted house", "demon", "night"],
               "A family moves into a haunted house where a demon awakens every night."),
    "war": (["War", "Drama", "History"], ["world war ii", "soldier", "battle", "survival"],
            "Young soldiers fight for survival during a brutal battle of World War II."),
    "animation": (["Animation", "Family"], ["talking animal", "friendship", "adventure", "forest"],
                  "A brave little fox and his forest friends go on an adventure to find home."),
}
COUNTRIES = {"space": "United States of America", "heist": "United States of America", "romance": "France",
             "horror": "Japan", "war": "United Kingdom", "animation": "Japan"}


def make(root: Path, per_theme: int = 10, n_users: int = 30, seed: int = 0) -> None:
    rnd = random.Random(seed)
    ml = root / "ml-latest-small"
    ml.mkdir(parents=True, exist_ok=True)
    movies, links, rows = [], [], []
    tid = 100
    for theme, (genres, kws, plot) in THEMES.items():
        for j in range(per_theme):
            tid += 1
            year = rnd.randint(1985, 2016)
            movies.append({
                "id": tid, "title": f"{theme.title()} Story {j + 1}", "original_title": f"{theme} {j}",
                "overview": plot + f" Episode {j + 1} adds a {rnd.choice(kws)} twist.",
                "tagline": "", "genres": json.dumps([{"id": 0, "name": g} for g in genres]),
                "keywords": json.dumps([{"id": 0, "name": k} for k in rnd.sample(kws, 3)]),
                "production_countries": json.dumps([{"iso_3166_1": "XX", "name": COUNTRIES[theme]}]),
                "original_language": "en", "runtime": 110,
                "release_date": f"{year}-05-01", "vote_average": round(rnd.uniform(5, 8.5), 1),
                "vote_count": rnd.randint(50, 5000),
            })
            links.append({"movieId": tid - 100, "imdbId": 1000 + tid, "tmdbId": tid})
    pd.DataFrame(movies).to_csv(root / "tmdb_5000_movies.csv", index=False)
    pd.DataFrame(links).to_csv(ml / "links.csv", index=False)
    pd.DataFrame([{"movieId": l["movieId"], "title": "x", "genres": "x"} for l in links]).to_csv(ml / "movies.csv", index=False)

    themes = list(THEMES)
    for u in range(1, n_users + 1):
        fav, hate = rnd.sample(themes, 2)
        for k, theme in enumerate(themes):
            ids = [k * per_theme + j + 1 for j in range(per_theme)]
            for mid in rnd.sample(ids, 6):
                r = 4.5 if theme == fav else (1.5 if theme == hate else 3.0)
                rows.append({"userId": u, "movieId": mid, "rating": r, "timestamp": rnd.randint(1, 10**6)})
    pd.DataFrame(rows).to_csv(ml / "ratings.csv", index=False)
    pd.DataFrame([{"userId": 1, "movieId": 1, "tag": "mind-bending", "timestamp": 1}]).to_csv(ml / "tags.csv", index=False)


if __name__ == "__main__":
    make(Path("data/raw"))
