"""Unit tests on a small synthetic dataset (no internet, no API key needed).

    pytest -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from cinerag.data import build_corpus  # noqa: E402
from cinerag.embeddings import TfidfEmbedder  # noqa: E402
from cinerag.index import VectorIndex  # noqa: E402
from cinerag.llm import LLMClient, grounding_report  # noqa: E402
from cinerag.profile import UserProfile, profile_from_movielens  # noqa: E402
from cinerag.query_parser import rule_based_parse  # noqa: E402
from cinerag.recommender import Recommender  # noqa: E402
from make_fixture import make  # noqa: E402


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    make(raw)
    df = build_corpus(raw / "ml-latest-small", raw / "tmdb_5000_movies.csv")
    emb = TfidfEmbedder().fit(df["doc"].tolist())
    vecs = emb.encode(df["doc"].tolist())
    r = Recommender(df, vecs, VectorIndex.build(vecs), emb, LLMClient(api_key=""))
    r.ratings = pd.read_csv(raw / "ml-latest-small" / "ratings.csv")
    return r


# ---------------- parser
@pytest.mark.parametrize("text,genres,excluded,years,countries", [
    ("Une comédie romantique française des années 90", {"Comedy", "Romance"}, set(), (1990, 1999), {"France"}),
    ("horror movies from the 80s", {"Horror"}, set(), (1980, 1989), set()),
    ("a war film but no romance please", {"War"}, {"Romance"}, (None, None), set()),
    ("Un film japonais sans horreur après 2005", set(), {"Horror"}, (2005, None), {"Japan"}),
    ("des films de gangsters", {"Crime"}, set(), (None, None), set()),
])
def test_rule_parser(text, genres, excluded, years, countries):
    i = rule_based_parse(text)
    assert set(i.genres) == genres
    assert set(i.exclude_genres) == excluded
    assert (i.year_min, i.year_max) == years
    assert set(i.countries) == countries


def test_reference_and_language():
    i = rule_based_parse("Je veux un film comme Inception, avec du suspense")
    assert i.reference_titles == ["Inception"]
    assert i.language == "fr"
    assert rule_based_parse("something like The Matrix").language == "en"


def test_out_of_scope(rec):
    assert rec.parse("What's the capital of Italy?").kind == "out_of_scope"
    assert rec.parse("recommend me something for tonight").in_scope


@pytest.mark.parametrize("text,kind", [
    ("hello", "greeting"), ("salut ça va ?", "greeting"), ("merci !", "greeting"),
    ("do you know Space Story 2", "film_info"), ("tu connais Heist Story 1 ?", "film_info"),
    ("spce stori 3", "film_info"), ("do you know a good horror film", "film_info"),
    ("a scary ghost film", "recommend"),
])
def test_message_kinds(rec, text, kind):
    assert rec.parse(text).kind == kind


def test_title_lookup_handles_typos_and_franchises(rec):
    assert rec.find_title("heist  story-2") == rec.find_title("Heist Story 2")
    assert rec.find_title("hiest story 2") == rec.find_title("Heist Story 2")
    assert len(rec.find_titles("space story")) >= 5


def test_film_info_answer(rec):
    resp = rec.chat("do you know Horror Story 3?", UserProfile(), log=False)
    assert resp.recommendations[0].title == "Horror Story 3"
    assert resp.grounding["grounding_rate"] == 1.0
    resp = rec.chat("do you know Oppenheimer", UserProfile(), log=False)
    assert "catalogue" in resp.answer


# ---------------- profile
def test_profile_feedback_moves_items():
    p = UserProfile()
    p.like(3)
    p.dislike(3)
    assert p.liked == [] and p.disliked == [3]
    p.like(3)
    assert p.liked == [3] and p.disliked == []


def test_profile_vector_moves_toward_likes(rec):
    p = UserProfile()
    p.like(0)  # a "space" film
    v = p.vector(rec.emb, 0.3)
    sims = rec.emb @ v
    assert rec.df.iloc[int(sims[1:].argmax()) + 1]["title"].startswith("Space")


def test_profile_from_movielens(rec):
    p = profile_from_movielens(1, rec.ratings, rec.df)
    assert p.liked and p.disliked


# ---------------- recommender
def test_filters_are_respected(rec):
    intent = rule_based_parse("japanese animation, no horror")
    recs = rec.recommend(intent, UserProfile(), k=5)
    assert recs
    for r in recs:
        assert "Animation" in r.genres and "Horror" not in r.genres and "Japan" in r.countries


def test_seen_and_reference_films_are_excluded(rec):
    p = UserProfile()
    p.like(0)
    intent = rule_based_parse("a space adventure like Space Story 2")
    ids = [r.item_id for r in rec.recommend(intent, p, k=5)]
    assert 0 not in ids and rec.find_title("Space Story 2") not in ids


def test_profile_drives_generic_request(rec):
    p = profile_from_movielens(1, rec.ratings, rec.df)
    fav = p.top_genres(rec.df, 1)[0]
    recs = rec.recommend(rule_based_parse("recommend me something"), p, k=3)
    assert all(fav in r.genres for r in recs)


def test_chat_offline_is_grounded(rec):
    resp = rec.chat("a heist thriller", UserProfile(), log=False)
    assert resp.recommendations and not resp.used_llm
    assert resp.grounding["grounding_rate"] == 1.0


def test_grounding_report_detects_invented_ids():
    g = grounding_report("Film A [#1] and Film B [#99]", {1, 2})
    assert g["grounding_rate"] == 0.5 and g["ungrounded_ids"] == [99]


def test_followup_keeps_filters_and_goes_older(rec):
    p = UserProfile()
    first = rec.chat("a romantic comedy from after 2005", p, log=False)
    p.like(first.recommendations[0].item_id)
    prev = {"intent": first.intent, "shown": [r.item_id for r in first.recommendations]}
    nxt = rec.chat("more like that, but older", p, log=False, prev=prev)
    assert nxt.intent.followup and nxt.intent.year_max == 2004
    assert nxt.recommendations and all(r.year <= 2004 for r in nxt.recommendations)
    assert all({"Comedy", "Romance"} <= set(r.genres) for r in nxt.recommendations)
    assert not set(prev["shown"]) & {r.item_id for r in nxt.recommendations}
    assert not rec.chat("a heist film", p, log=False, prev=prev).intent.followup
