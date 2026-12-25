"""Turn a free-text request into a structured intent (filters + semantic text).

Two parsers:
- rule_based_parse: keywords and regexes (French + English), works offline.
- llm_parse: asks the LLM for JSON; its result is merged with the rule-based one.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

TMDB_GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
               "Family", "Fantasy", "Foreign", "History", "Horror", "Music", "Mystery", "Romance",
               "Science Fiction", "TV Movie", "Thriller", "War", "Western"]

GENRE_SYNONYMS = {
    "Action": ["action"],
    "Adventure": ["adventure", "aventure"],
    "Animation": ["animation", "anime", "animated", "dessin anime", "cartoon"],
    "Comedy": ["comedy", "comedie", "funny", "drole", "humour", "humor"],
    "Crime": ["crime", "gangster", "mafia", "policier", "heist"],
    "Documentary": ["documentary", "documentaire"],
    "Drama": ["drama", "drame", "dramatique"],
    "Family": ["family", "famille", "kids", "enfants"],
    "Fantasy": ["fantasy", "fantastique", "magic", "magie"],
    "History": ["history", "historical", "historique", "histoire"],
    "Horror": ["horror", "horreur", "scary", "effrayant", "epouvante"],
    "Music": ["music", "musical", "musique", "comedie musicale"],
    "Mystery": ["mystery", "mystere", "enigme"],
    "Romance": ["romance", "romantic", "romantique", "love story", "amour"],
    "Science Fiction": ["science fiction", "sci-fi", "scifi", "sf", "space", "espace", "futuriste"],
    "Thriller": ["thriller", "suspense"],
    "War": ["war", "guerre"],
    "Western": ["western", "cowboy"],
}

COUNTRY_SYNONYMS = {
    "France": ["french", "france", "francais"],
    "United States of America": ["american", "usa", "us ", "americain", "hollywood"],
    "United Kingdom": ["british", "uk", "english film", "britannique", "anglais"],
    "Japan": ["japanese", "japan", "japonais", "japon"],
    "South Korea": ["korean", "korea", "coreen", "coree"],
    "India": ["indian", "bollywood", "indien", "inde"],
    "Italy": ["italian", "italy", "italien", "italie"],
    "Germany": ["german", "germany", "allemand", "allemagne"],
    "Spain": ["spanish", "spain", "espagnol", "espagne"],
    "China": ["chinese", "china", "chinois", "chine"],
    "Canada": ["canadian", "canada", "canadien"],
}

NEGATIONS = ["no ", "not ", "without ", "avoid ", "except ", "pas de ", "pas d'", "sans ",
             "pas un ", "pas une ", "eviter ", "sauf "]


KINDS = ("recommend", "film_info", "greeting", "out_of_scope")


@dataclass
class QueryIntent:
    text: str
    genres: list[str] = field(default_factory=list)
    exclude_genres: list[str] = field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None
    countries: list[str] = field(default_factory=list)
    reference_titles: list[str] = field(default_factory=list)
    in_scope: bool = True
    language: str = "en"
    kind: str = "recommend"  # recommend | film_info | greeting | out_of_scope
    weak_info: bool = False  # "what is X": film_info only if X is in the catalogue
    followup: bool = False   # built from the previous request ("more like that, but older")

    def describe(self) -> str:
        bits = []
        if self.genres:
            bits.append("genres=" + "/".join(self.genres))
        if self.exclude_genres:
            bits.append("not " + "/".join(self.exclude_genres))
        if self.year_min or self.year_max:
            bits.append(f"years={self.year_min or '...'}-{self.year_max or '...'}")
        if self.countries:
            bits.append("country=" + "/".join(self.countries))
        if self.reference_titles:
            bits.append("like " + ", ".join(self.reference_titles))
        if self.followup:
            bits.insert(0, "follow-up")
        return "; ".join(bits) or "no explicit filter"


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


FILM_WORDS = ["film", "movie", "watch", "cinema", "recommend", "suggest", "something", "anything",
              "regarder", "voir", "recommande", "conseille", "propose", "quelque chose", "ce soir",
              "tonight", "serie", "flick", "masterpiece", "chef-d", "similar"]


def detect_language(text: str) -> str:
    if re.search(r"[éèêàçùâîôœ]", text.lower()):
        return "fr"
    t = " " + strip_accents(text.lower()) + " "
    fr_words = [" je ", " un ", " une ", " des ", " film", " pas ", " avec ", " comme ", " veux ",
                " aime ", " recommande", " quelque ", " moi ", " le ", " la ", " les ", " du ",
                " quel ", " quelle ", " est ", " il ", " fait ", " ce ", " soir ", " pour "]
    return "fr" if sum(w in t for w in fr_words) >= 2 else "en"


GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|yo|salut|bonjour|bonsoir|coucou|cc|slt|salam|aslema|ahla|merci|thanks|thank you|"
    r"how are you|ca va|ça va|good (morning|evening))\b[\s!.,?]*(\w+[\s!.,?]*){0,3}$", re.I)

# "do you know X" is clearly about a film; "what is X" only if X is a film of the catalogue.
STRONG_INFO = (r"do you know|have you seen|have you heard of|tell me about|info(?:rmation)? (?:on|about)|"
               r"tu connais|vous connaissez|connais[- ]tu|parle[- ]moi de|parlez[- ]moi de|t'as vu|as[- ]tu vu")
WEAK_INFO = r"what is|what's|whats|who is in|c'?est quoi|qu'?est[- ]ce que"
FILM_INFO_RE = re.compile(
    r"^\s*(?P<verb>" + STRONG_INFO + "|" + WEAK_INFO + r")\s+"
    r"(?:the (?:film|movie)\s+|le film\s+|the\s+)?(?P<title>.+?)[\s?!.]*$", re.I)


FOLLOWUP_RE = re.compile(
    r"\b(more like (that|this|these|those|it|them)|like (that|this) one|same (kind|thing|but)|another|other ones|"
    r"others|again|older|newer|more recent|recent ones|earlier|less old|"
    r"plus (anciens?|vieux|recents?|recentes?)|d'autres|un autre|une autre|encore|pareils?|similaires?|"
    r"comme (ca|celui-la|celui-ci|ceux-la))\b", re.I)
OLDER_RE = re.compile(r"\b(older|earlier|classic|plus (anciens?|vieux)|anciens?)\b", re.I)
NEWER_RE = re.compile(r"\b(newer|more recent|recent|less old|plus (recents?|recentes?)|recents?)\b", re.I)


def is_followup(text: str) -> bool:
    return bool(FOLLOWUP_RE.search(strip_accents(text)))


def normalize_title(s: str) -> str:
    """'X-Men: First Class' -> 'xmenfirstclass' so that 'xmen' or 'x men' still match."""
    return re.sub(r"[^a-z0-9]", "", strip_accents(s.lower()))


def looks_in_scope(text: str, intent: "QueryIntent") -> bool:
    """Offline guess: the message is about films if it has a filter or a film-related word."""
    if intent.genres or intent.exclude_genres or intent.reference_titles:
        return True  # a country or a year alone ("capital of Italy") is not enough
    t = strip_accents(text.lower())
    return any(w in t for w in FILM_WORDS)


def _find_years(t: str) -> tuple[int | None, int | None]:
    # decades: "90s", "1990s", "annees 90", "années 2000"
    m = re.search(r"(?:annees\s*)?(19|20)?(\d0)\s*'?s\b", t) or re.search(r"annees\s*(19|20)?(\d0)\b", t)
    if m:
        century, dec = m.group(1), int(m.group(2))
        start = int(century + str(dec)) if century else (1900 + dec if dec >= 30 else 2000 + dec)
        return start, start + 9
    m = re.search(r"(?:between|entre)\s*(\d{4})\s*(?:and|et|-)\s*(\d{4})", t)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(?:after|since|apres|depuis|post)\s*(\d{4})", t)
    if m:
        return int(m.group(1)), None
    m = re.search(r"(?:before|avant|pre)\s*(\d{4})", t)
    if m:
        return None, int(m.group(1))
    if re.search(r"\b(recent|recents|recente|new|nouveau|latest)\b", t):
        return 2010, None
    if re.search(r"\b(classic|classique|old|vieux|ancien)\b", t):
        return None, 1990
    return None, None


def _find_references(text: str) -> list[str]:
    """'like Inception', 'comme Interstellar', 'similar to The Matrix'."""
    pattern = r"(?:like|similar to|such as|comme|similaire a|similaire à|dans le style de|du genre de)\s+([A-Z0-9][^,.;!?]*)"
    refs = []
    for m in re.finditer(pattern, text):
        title = re.split(r"\s+(?:and|et|but|mais|or|ou|with|avec)\s+", m.group(1).strip())[0]
        if title:
            refs.append(title.strip(" '\""))
    return refs[:3]


def rule_based_parse(text: str) -> QueryIntent:
    t = " " + strip_accents(text.lower()) + " "
    intent = QueryIntent(text=text, language=detect_language(text))

    for genre, words in GENRE_SYNONYMS.items():
        for w in words:
            for m in re.finditer(r"(?<![a-z])" + re.escape(w) + r"s?(?![a-z])", t):
                window = t[max(0, m.start() - 12):m.start()]
                negated = any(neg in window for neg in NEGATIONS)
                target = intent.exclude_genres if negated else intent.genres
                if genre not in target:
                    target.append(genre)
    intent.genres = [g for g in intent.genres if g not in intent.exclude_genres]

    for country, words in COUNTRY_SYNONYMS.items():
        if any(re.search(r"(?<![a-z])" + re.escape(w.strip()) + r"(?:e|s|es|ne|nes)?(?![a-z])", t)
               for w in words):  # french feminine / plural: francaise, coreennes...
            intent.countries.append(country)

    intent.year_min, intent.year_max = _find_years(t)
    intent.reference_titles = _find_references(text)
    intent.in_scope = looks_in_scope(text, intent)
    intent.kind = "recommend" if intent.in_scope else "out_of_scope"

    if GREETING_RE.match(text) and not intent.genres:
        intent.kind, intent.in_scope = "greeting", True
    m = FILM_INFO_RE.match(text)
    if m:
        intent.kind, intent.in_scope = "film_info", True
        intent.weak_info = not re.fullmatch(STRONG_INFO, m.group("verb"), re.I)
        intent.reference_titles = [m.group("title").strip(" '\"")]
    return intent


def merge_intents(base: QueryIntent, llm: dict) -> QueryIntent:
    """Combine the LLM JSON with the rule-based intent (LLM wins when it is valid)."""
    def valid_genres(xs):
        return [g for g in (xs or []) if g in TMDB_GENRES]

    base.genres = valid_genres(llm.get("genres")) or base.genres
    base.exclude_genres = valid_genres(llm.get("exclude_genres")) or base.exclude_genres
    base.genres = [g for g in base.genres if g not in base.exclude_genres]
    for key in ("year_min", "year_max"):
        v = llm.get(key)
        if isinstance(v, int) and 1900 <= v <= 2030:
            setattr(base, key, v)
    if llm.get("countries"):
        base.countries = [str(c) for c in llm["countries"]][:3]
    if llm.get("reference_titles"):
        base.reference_titles = [str(t) for t in llm["reference_titles"]][:3]
    # Rules are precise for greetings and "do you know X": keep them. Otherwise trust the LLM.
    rule_is_sure = base.kind == "greeting" or (base.kind == "film_info" and not base.weak_info)
    if not rule_is_sure and llm.get("kind") in KINDS:
        base.kind = llm["kind"]
        if base.kind == "film_info" and llm.get("reference_titles"):
            base.reference_titles = [str(t) for t in llm["reference_titles"]][:3]
    base.in_scope = base.kind != "out_of_scope"
    if llm.get("language") in ("fr", "en", "ar"):
        base.language = llm["language"]
    return base
