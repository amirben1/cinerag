"""The RAG recommender: understand -> retrieve -> filter -> score -> explain.

    request ──► QueryIntent (rules + LLM)
            ──► query vector (request text + reference films)
            ──► FAISS top-N candidates
            ──► metadata filters (genre, year, country, seen films, avoided genres)
            ──► hybrid score  = w_q·sim(query) + w_p·sim(profile) + w_quality·quality + genre bonus
            ──► top-K + reasons ──► LLM answer grounded on those K films only
"""
from __future__ import annotations

import difflib
import re
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import config
from .data import load_corpus
from .embeddings import load_meta, make_embedder
from .index import VectorIndex
from .llm import GREETINGS, OUT_OF_SCOPE, LLMClient, cited_ids, grounding_report, template_answer
from .profile import UserProfile
from .query_parser import (NEWER_RE, OLDER_RE, TMDB_GENRES, QueryIntent, is_followup, looks_in_scope,
                           merge_intents, normalize_title, rule_based_parse, strip_accents)


@dataclass
class Recommendation:
    item_id: int
    title: str
    year: int | None
    genres: list[str]
    countries: list[str]
    overview: str
    vote_average: float
    vote_count: int
    score: float
    components: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


@dataclass
class Response:
    answer: str
    recommendations: list[Recommendation]
    intent: QueryIntent
    grounding: dict
    used_llm: bool
    latency_s: float
    llm_error: str = ""


class Recommender:
    def __init__(self, corpus: pd.DataFrame, embeddings: np.ndarray, index: VectorIndex,
                 embedder, llm: LLMClient | None = None):
        self.df = corpus
        self.emb = embeddings
        self.index = index
        self.embedder = embedder
        self.llm = llm or LLMClient(api_key="")
        self._titles = self.df["title"].str.lower().tolist()
        self._norm = [normalize_title(t) for t in self.df["title"]]
        self._votes = self.df["vote_count"].to_numpy()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, llm: LLMClient | None = None) -> "Recommender":
        meta = load_meta(config.EMBED_META_PATH)
        embedder = make_embedder(meta["embedder"], config.MINILM_MODEL, config.TFIDF_PATH, fitted=True)
        return cls(load_corpus(config.CORPUS_PATH), np.load(config.EMBEDDINGS_PATH),
                   VectorIndex.load(config.INDEX_PATH), embedder, llm or LLMClient())

    # ------------------------------------------------------------------ helpers
    def find_titles(self, title: str, limit: int = 8) -> list[int]:
        """All catalogue films matching a (possibly misspelled) title, best match first.

        'xmen' -> X-Men, X-Men: First Class, X-Men: The Last Stand... (most voted first).
        Matching is done on normalised titles (lower case, no spaces or punctuation).
        """
        q = normalize_title(title)
        if len(q) < 2:
            return []
        exact = [i for i, t in enumerate(self._norm) if t == q]
        prefix = [i for i, t in enumerate(self._norm) if t.startswith(q) and i not in exact]
        if len(q) >= 4:  # "lord of the rings" inside "thelordoftherings..."
            prefix += [i for i, t in enumerate(self._norm) if q in t and i not in exact and i not in prefix]
        hits = exact + sorted(prefix, key=lambda i: -self._votes[i])
        if not hits:
            close = difflib.get_close_matches(q, self._norm, n=3, cutoff=0.75)
            if close:  # a typo: "xman" -> "xmen", then take the whole franchise
                return self.find_titles(self.df.at[self._norm.index(close[0]), "title"], limit)
        return hits[:limit]

    TRIGGERS = {"like", "to", "as", "than", "about", "comme", "de", "du", "a", "à", "connais", "know", "seen", "vu"}

    def titles_in_text(self, text: str, after_trigger_only: bool) -> list[str]:
        """Catalogue titles written inside a sentence ('... like the amazing spiderman' -> The Amazing Spider-Man).

        Tries the longest word sequence first; single words must be at least 6 letters
        so that common words ("her", "up", "love") are not taken for titles.
        """
        words = re.findall(r"[\w'\-:]+", text)
        norm_set = set(self._norm)
        starts = [i + 1 for i, w in enumerate(words) if w.lower() in self.TRIGGERS] if after_trigger_only \
            else range(len(words))
        found = []
        for start in starts:
            for n in range(min(8, len(words) - start), 0, -1):
                q = normalize_title(" ".join(words[start:start + n]))
                if len(q) < (6 if n == 1 else 4) or q in ("the", "film", "movie"):
                    continue
                if q in norm_set or (n >= 2 and difflib.get_close_matches(q, self._norm, n=1, cutoff=0.9)):
                    found.append(" ".join(words[start:start + n]))
                    break
        return found[:3]

    def find_title(self, title: str) -> int | None:
        hits = self.find_titles(title)
        return hits[0] if hits else None

    def search_titles(self, text: str, limit: int = 10) -> pd.DataFrame:
        mask = self.df["title"].str.contains(text, case=False, regex=False)
        return self.df[mask].sort_values("vote_count", ascending=False).head(limit)

    def parse(self, message: str) -> QueryIntent:
        intent = rule_based_parse(message)
        llm_json = self.llm.parse_query(message, TMDB_GENRES)
        if llm_json:
            intent = merge_intents(intent, llm_json)
        # "what is X" where X is not a film we know: back to a normal request or out of scope.
        if intent.kind == "film_info" and intent.weak_info and \
                not any(self.find_titles(t) for t in intent.reference_titles):
            intent.reference_titles = []
            intent.kind = "recommend" if looks_in_scope(message, intent) else "out_of_scope"
            intent.in_scope = intent.kind != "out_of_scope"
        # "something like the amazing spiderman": reference titles written in lower case.
        if intent.kind == "recommend" and not intent.reference_titles:
            intent.reference_titles = self.titles_in_text(message, after_trigger_only=True)
        # "I have questions about spiderman": a known title inside an "off-topic" message.
        if intent.kind == "out_of_scope":
            titles = self.titles_in_text(message, after_trigger_only=False)
            if titles:
                intent.kind, intent.in_scope, intent.reference_titles = "film_info", True, titles
        # A message that is just a title ("xman", "Inception") is a question about that film.
        if intent.kind in ("out_of_scope", "recommend") and not intent.genres and len(message.split()) <= 6:
            q = normalize_title(message)
            if len(q) >= 3 and (q in self._norm or difflib.get_close_matches(q, self._norm, n=1, cutoff=0.85)):
                intent.kind, intent.in_scope, intent.reference_titles = "film_info", True, [message.strip(" ?!.")]
        return intent

    @staticmethod
    def _is_generic(intent: QueryIntent) -> bool:
        """'Recommend me something' carries no semantic content: rely on the profile."""
        if intent.genres or intent.reference_titles or intent.countries or intent.year_min or intent.year_max:
            return False
        vague = re.search(r"\b(something|anything|surprise|tonight|this evening|whatever|any film|any movie|"
                          r"quelque chose|n'importe|ce soir|surprends)\b",
                          strip_accents(intent.text.lower()))
        return bool(vague) or len(intent.text.split()) < 5

    def _passes_filters(self, row, intent: QueryIntent, profile: UserProfile) -> bool:
        genres = set(row.genres)
        if intent.genres and not genres & set(intent.genres):
            return False
        if genres & set(intent.exclude_genres) or genres & set(profile.disliked_genres):
            return False
        if pd.notna(row.year):
            if intent.year_min and row.year < intent.year_min:
                return False
            if intent.year_max and row.year > intent.year_max:
                return False
        elif intent.year_min or intent.year_max:
            return False
        if intent.countries and not set(row.countries) & set(intent.countries):
            return False
        return True

    # ------------------------------------------------------------------ core
    def recommend(self, intent: QueryIntent, profile: UserProfile, k: int = config.TOP_K,
                  exclude: set[int] | None = None) -> list[Recommendation]:
        ref_ids = [i for i in (self.find_title(t) for t in intent.reference_titles) if i is not None]
        generic = self._is_generic(intent)
        p_vec = profile.vector(self.emb, config.DISLIKE_PENALTY)

        # 1. Query vector: request text, pulled toward the reference films if any.
        q_vec = None
        if not generic:
            q_vec = self.embedder.encode([intent.text])[0]
            if ref_ids:
                q_vec = 0.4 * q_vec + 0.6 * self.emb[ref_ids].mean(axis=0)
            q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-9)

        # 2. Weights adapt to what we know.
        w_q, w_p, w_qual = config.W_QUERY, config.W_PROFILE, config.W_QUALITY
        if q_vec is None:
            w_q, w_p = 0.0, w_p + w_q
        if p_vec is None:
            w_q, w_p = w_q + w_p, 0.0
        search_vec = q_vec if q_vec is not None else p_vec

        # 3. Retrieve candidates with FAISS (or take everything for a cold-start generic request).
        excluded = profile.seen | set(ref_ids) | set(exclude or ())
        if search_vec is None:
            cand_ids = self.df["item_id"].to_numpy()
        else:
            cand_ids, _ = self.index.search(search_vec, config.N_CANDIDATES)
            kept = [i for i in cand_ids if i not in excluded and
                    self._passes_filters(self.df.iloc[i], intent, profile)]
            if len(kept) < k:  # strict filters: widen to the whole catalogue
                cand_ids, _ = self.index.search(search_vec, self.index.size)
        cand = [int(i) for i in cand_ids if i >= 0 and i not in excluded
                and self._passes_filters(self.df.iloc[i], intent, profile)]
        if not cand:
            return []
        # "comédie romantique" = Comedy AND Romance: keep only films with all requested genres
        # when there are enough of them, otherwise rank them first (bonus below).
        full = set()
        if len(intent.genres) >= 2:
            wanted = set(intent.genres)
            full = {i for i in cand if wanted <= set(self.df.at[i, "genres"])}
            if len(full) >= k:
                cand = [i for i in cand if i in full]

        # 4. Hybrid score.
        cand = np.array(cand)
        q_sim = self.emb[cand] @ q_vec if q_vec is not None else np.zeros(len(cand))
        p_sim = self.emb[cand] @ p_vec if p_vec is not None else np.zeros(len(cand))
        quality = self.df["quality"].to_numpy()[cand]
        fav = set(profile.top_genres(self.df)) | set(intent.genres)
        bonus = np.array([0.03 * len(set(self.df.at[i, "genres"]) & fav) + (0.10 if i in full else 0.0)
                          for i in cand])
        score = w_q * q_sim + w_p * p_sim + w_qual * quality + bonus

        order = np.argsort(-score)[:k]
        return [self._make_rec(int(cand[j]), float(score[j]),
                               {"query_sim": round(float(q_sim[j]), 3), "profile_sim": round(float(p_sim[j]), 3),
                                "quality": round(float(quality[j]), 3), "genre_bonus": round(float(bonus[j]), 3)},
                               intent, profile, ref_ids) for j in order]

    def _make_rec(self, i: int, score: float, comp: dict, intent: QueryIntent,
                  profile: UserProfile, ref_ids: list[int]) -> Recommendation:
        row = self.df.iloc[i]
        reasons = []
        shared = [g for g in row.genres if g in set(intent.genres) | set(profile.top_genres(self.df))]
        if shared:
            reasons.append("matches your genres: " + ", ".join(shared))
        anchors = ref_ids + profile.liked
        if anchors:
            sims = self.emb[anchors] @ self.emb[i]
            j = int(np.argmax(sims))
            if sims[j] > 0.35:
                kind = "you asked for something like" if anchors[j] in ref_ids else "close to a film you liked:"
                reasons.append(f"{kind} {self.df.at[anchors[j], 'title']} (similarity {sims[j]:.2f})")
        words = {w.strip(".,!?").lower() for w in intent.text.split() if len(w) > 3}
        kw = [k for k in row.keywords if k.lower() in words or any(w in k.lower() for w in words)][:3]
        if kw:
            reasons.append("keywords: " + ", ".join(kw))
        if row.vote_count >= 300 and row.vote_average >= 7.0:
            reasons.append(f"highly rated ({row.vote_average}/10, {row.vote_count} votes)")
        return Recommendation(
            item_id=i, title=row.title, year=int(row.year) if pd.notna(row.year) else None,
            genres=list(row.genres), countries=list(row.countries), overview=row.overview,
            vote_average=float(row.vote_average), vote_count=int(row.vote_count),
            score=round(score, 4), components=comp, reasons=reasons)

    def build_context(self, recs: list[Recommendation]) -> str:
        """The retrieved passages handed to the LLM (the 'R' of RAG)."""
        blocks = []
        for r in recs:
            row = self.df.iloc[r.item_id]
            blocks.append(
                f"[#{r.item_id}] {r.title} ({r.year}) | Genres: {', '.join(r.genres)} | "
                f"Country: {', '.join(r.countries[:2]) or 'n/a'} | Rating: {r.vote_average}/10 ({r.vote_count} votes)\n"
                f"Keywords: {', '.join(row.keywords[:10]) or 'n/a'}\n"
                f"Synopsis: {r.overview[:450]}\n"
                f"Why (signals): {'; '.join(r.reasons) or 'semantic similarity to the request'}")
        return "\n\n".join(blocks)

    # ------------------------------------------------------------------ follow-ups
    def resolve_followup(self, message: str, intent: QueryIntent, prev: dict | None,
                         profile: UserProfile) -> QueryIntent:
        """'more like that, but older': keep the previous request and apply the change.

        prev = {"intent": QueryIntent, "shown": [item_ids shown last turn]}
        """
        if not prev or intent.kind not in ("recommend", "out_of_scope") or intent.reference_titles:
            return intent
        if not is_followup(message):
            return intent
        p: QueryIntent = prev["intent"]
        shown = prev.get("shown") or []
        new = QueryIntent(text=p.text, language=intent.language, kind="recommend", in_scope=True,
                          genres=intent.genres or list(p.genres),
                          exclude_genres=list(set(p.exclude_genres) | set(intent.exclude_genres)),
                          countries=intent.countries or list(p.countries),
                          year_min=intent.year_min or p.year_min, year_max=intent.year_max or p.year_max)
        t = strip_accents(message)
        years = [int(self.df.at[i, "year"]) for i in shown if pd.notna(self.df.at[i, "year"])]
        if OLDER_RE.search(t):
            ref = p.year_min or (int(np.median(years)) if years else None)
            new.year_min, new.year_max = None, (ref - 1 if ref else None)
        elif NEWER_RE.search(t):
            ref = p.year_max or (int(np.median(years)) if years else None)
            new.year_min, new.year_max = (ref + 1 if ref else None), None
        # "like that": the film liked from the last answer, else its first suggestion
        liked_shown = [i for i in shown if i in profile.liked]
        anchor = liked_shown[0] if liked_shown else (shown[0] if shown else None)
        if anchor is not None:
            new.reference_titles = [self.df.at[anchor, "title"]]
            new.text = f"{p.text} {self.df.at[anchor, 'title']}"
        new.followup = True
        return new

    # ------------------------------------------------------------------ chat turn
    def chat(self, message: str, profile: UserProfile, k: int = config.TOP_K, log: bool = True,
             history: list[dict] | None = None, prev: dict | None = None) -> Response:
        """One conversation turn. `history` = previous messages [{"role", "content"}]."""
        t0 = time.time()
        self.llm.last_error = ""
        intent = self.parse(message)
        intent = self.resolve_followup(message, intent, prev, profile)
        exclude = set(prev.get("shown") or []) if prev and getattr(intent, "followup", False) else set()
        hist = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in (history or [])[-6:])

        if intent.kind == "greeting":
            resp = Response(GREETINGS.get(intent.language, GREETINGS["en"]), [], intent, {"cited": 0},
                            False, round(time.time() - t0, 2))
        elif not intent.in_scope:
            resp = Response(OUT_OF_SCOPE.get(intent.language, OUT_OF_SCOPE["en"]), [], intent, {"cited": 0},
                            self.llm.available, round(time.time() - t0, 2))
        elif intent.kind == "film_info":
            resp = self._film_info(message, intent, profile, k, hist, t0)
        else:
            recs = self.recommend(intent, profile, k, exclude)
            answer = self.llm.answer(message, profile.summary(self.df), self.build_context(recs),
                                     intent.language, hist)
            used_llm = answer is not None
            answer = answer or template_answer(recs, intent.language)
            resp = Response(answer, recs, intent, grounding_report(answer, {r.item_id for r in recs}),
                            used_llm, round(time.time() - t0, 2))
        # Show the film cards in the order the answer cites them, then the uncited ones.
        order = {i: n for n, i in enumerate(dict.fromkeys(cited_ids(resp.answer)))}
        resp.recommendations.sort(key=lambda r: order.get(r.item_id, len(order)))
        resp.llm_error = self.llm.last_error
        if log:
            self._log(message, profile, resp)
        return resp

    def _film_info(self, message: str, intent: QueryIntent, profile: UserProfile, k: int,
                   hist: str, t0: float) -> Response:
        """'Do you know X-Men?': describe the film from the corpus, then suggest similar ones."""
        title = intent.reference_titles[0] if intent.reference_titles else message
        hits = [i for i in self.find_titles(title) if i not in profile.disliked]
        fr = intent.language == "fr"

        if not hits and intent.genres:  # "do you know a good horror film?" -> normal recommendation
            intent.kind, intent.reference_titles = "recommend", []
            recs = self.recommend(intent, profile, k)
            answer = self.llm.answer(message, profile.summary(self.df), self.build_context(recs),
                                     intent.language, hist)
            used_llm = answer is not None
            answer = answer or template_answer(recs, intent.language)
            return Response(answer, recs, intent, grounding_report(answer, {r.item_id for r in recs}),
                            used_llm, round(time.time() - t0, 2))
        if not hits:  # not in the catalogue: fall back to a semantic search on the request
            intent.reference_titles = []
            similar = self.recommend(QueryIntent(text=title, language=intent.language), profile, k)
            context = f"MAIN: '{title}' is NOT in the catalogue.\n\nSIMILAR:\n" + self.build_context(similar)
            recs = similar
        else:
            main, franchise = hits[0], hits[1:6]
            sim_intent = QueryIntent(text=self.df.at[main, "doc"][:300], language=intent.language,
                                     reference_titles=[self.df.at[main, "title"]])
            similar = [r for r in self.recommend(sim_intent, profile, k + len(franchise)) if r.item_id not in franchise][:k]
            main_rec = self._make_rec(main, 1.0, {}, intent, profile, [])
            fr_lines = "; ".join(f"{self.df.at[i, 'title']} ({self.df.at[i, 'year']}) [#{i}]" for i in franchise)
            context = ("MAIN:\n" + self.build_context([main_rec]) +
                       (f"\n\nFRANCHISE: {fr_lines}" if franchise else "") +
                       "\n\nSIMILAR:\n" + self.build_context(similar))
            recs = [main_rec] + similar

        answer = self.llm.answer(message, profile.summary(self.df), context, intent.language, hist, info=True)
        used_llm = answer is not None
        if answer is None:
            if hits:
                m = self.df.iloc[hits[0]]
                head = (f"Oui ! {m.title} ({m.year}) [#{hits[0]}] — {', '.join(m.genres)}, noté {m.vote_average}/10.\n"
                        if fr else f"Yes! {m.title} ({m.year}) [#{hits[0]}] — {', '.join(m.genres)}, rated {m.vote_average}/10.\n")
                body = head + m.overview + "\n\n" + template_answer(recs[1:], intent.language)
            else:
                body = ((f"Je n'ai pas « {title} » dans mon catalogue. " if fr else
                         f"I don't have \"{title}\" in my catalogue. ") + template_answer(recs, intent.language))
            answer = body
        allowed = {r.item_id for r in recs} | set(hits[:6])
        return Response(answer, recs, intent, grounding_report(answer, allowed), used_llm, round(time.time() - t0, 2))

    def _log(self, message: str, profile: UserProfile, resp: Response) -> None:
        entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "user": profile.name, "message": message,
                 "intent": asdict(resp.intent), "recs": [r.item_id for r in resp.recommendations],
                 "grounding": resp.grounding, "used_llm": resp.used_llm, "llm_error": resp.llm_error, "latency_s": resp.latency_s}
        try:
            config.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(config.LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass
