"""LLM layer (Groq API): query understanding + grounded, explained recommendations.

If no API key is set, or the API fails, a template-based answer is produced from the
same retrieved context so the app keeps working (and the two can be compared).
"""
from __future__ import annotations

import json
import re

from . import config

PARSE_SYSTEM = """You analyse a message sent to a film recommendation chatbot. Reply with JSON only:
{"kind": "recommend"|"film_info"|"greeting"|"out_of_scope",
   // recommend   : the user wants film suggestions (even vague: "something for tonight")
   // film_info   : the user asks about a specific film or franchise ("do you know xmen", "tell me about Alien")
   // greeting    : hello / thanks / small talk
   // out_of_scope: clearly unrelated to films (weather, homework, maths, emails...)
   // When in doubt between recommend and out_of_scope, choose recommend.
 "language": "fr"|"en"|"ar",  // language of the user's message
 "genres": [..], "exclude_genres": [..],   // only from: %s
 "year_min": int|null, "year_max": int|null,
 "countries": [..],          // full English names, e.g. "France", "South Korea"
 "reference_titles": [..]}   // films the user names, with the spelling corrected ("xmen" -> "X-Men")
Use null or [] when something is not mentioned. Do not invent filters."""

ANSWER_SYSTEM = """You are CineRAG, a film recommendation assistant.
STRICT RULES:
1. Recommend ONLY films from the CONTEXT list. Never mention any other film as a recommendation.
2. Cite each recommended film with its id in square brackets, e.g. "Inception (2010) [#12]".
3. Start with one short sentence introducing the picks. Then one bullet per film, formatted as
   "- **Title** (year) [#id] — why it fits", in 1-2 sentences, using ONLY facts from its CONTEXT
   entry (genres, keywords, synopsis, rating) and its "why" signals (similar to the requested or
   liked film, shared genres). Do not invent actors, directors, awards or plot details.
4. Recommend 3 to 5 films, best first. You only see the few films in CONTEXT, not the whole
   catalogue: never claim a film is "the only one" or that nothing else exists. If some CONTEXT films
   match only part of the request (e.g. a drama instead of a comedy), you may still present them as
   alternatives and say how they differ. If the CONTEXT is empty, say so and suggest how to relax the request.
5. Answer in the user's language (%s). Be warm and concise. No markdown tables.
6. Use the conversation so far to understand follow-ups ("more like the second one", "older ones")."""

INFO_SYSTEM = """You are CineRAG, a film recommendation assistant.
The user asks about a film. The CONTEXT gives the film found in the catalogue (MAIN), other films of
the same franchise if any, and similar films retrieved from the catalogue.
1. Present the MAIN film in 2-3 sentences using ONLY facts from its CONTEXT entry (year, genres,
   synopsis, rating). Do not invent actors, directors or awards.
2. If franchise films are listed, name them briefly with their year.
3. Then suggest 2-4 of the SIMILAR films, each cited as "Title (year) [#id]" with a one-line reason.
4. If the CONTEXT says the film is not in the catalogue, say so honestly and propose the similar films.
5. Answer in the user's language (%s). Be warm and concise. No markdown tables."""

GREETINGS = {
    "fr": "Bonjour ! Je suis CineRAG 🎬. Dites-moi ce que vous avez envie de voir (un genre, une époque, "
          "un film que vous avez aimé...) ou demandez-moi « tu connais Inception ? ».",
    "en": "Hi! I'm CineRAG 🎬. Tell me what you feel like watching (a genre, a decade, a film you loved...) "
          "or ask me \"do you know Inception?\".",
}

OUT_OF_SCOPE = {
    "fr": "Je suis un assistant de recommandation de films : je ne peux pas répondre à cette question. "
          "Dites-moi plutôt quel genre de film vous avez envie de voir !",
    "en": "I'm a film recommendation assistant, so I can't help with that. "
          "Tell me what kind of film you feel like watching instead!",
}


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key if api_key is not None else config.GROQ_API_KEY
        self.model = model or config.GROQ_MODEL
        self.client = None
        self.last_error = ""
        if self.api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
            except Exception as e:  # missing package, bad key format...
                self.last_error = str(e)

    @property
    def available(self) -> bool:
        return self.client is not None

    # Models that cannot chat (speech, safety classifiers...) are ignored.
    NON_CHAT = ("whisper", "tts", "guard", "playai", "orpheus", "distil", "prompt-guard", "safeguard")
    # Preferred families, best first, for when the configured model is gone.
    PREFERRED = ("gpt-oss-120b", "llama-4-maverick", "llama-4", "70b", "qwen", "kimi", "gpt-oss", "llama")

    def list_models(self) -> list[str]:
        """Chat models this API key can use right now (asked to Groq, never hard-coded)."""
        if not self.client:
            return []
        try:
            ids = [m.id for m in self.client.models.list().data]
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return []
        return sorted(i for i in ids if not any(x in i.lower() for x in self.NON_CHAT))

    def pick_model(self) -> str | None:
        """Switch to the best available model when the configured one no longer exists."""
        models = self.list_models()
        for pref in self.PREFERRED:
            for m in models:
                if pref in m.lower():
                    self.model = m
                    return m
        if models:
            self.model = models[0]
            return models[0]
        return None

    def check(self) -> tuple[bool, str]:
        """Send a tiny request to Groq: (ok, message)."""
        if not self.api_key:
            return False, "GROQ_API_KEY is empty: put your key in the .env file."
        if not self.client:
            return False, f"Groq client could not start: {self.last_error}"
        try:
            out = self._chat("Reply with the single word OK.", "ping", temperature=0)
            return True, f"Groq answered: {out.strip()[:40]} (model {self.model})"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    def _chat(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.4,
              _retry: bool = True) -> str:
        try:
            return self._call(system, user, json_mode, temperature)
        except Exception as e:
            # The configured model was retired: pick an available one once, then retry.
            gone = "model_not_found" in str(e) or "decommissioned" in str(e)
            if _retry and gone and self.pick_model():
                return self._chat(system, user, json_mode, temperature, _retry=False)
            raise

    def _call(self, system: str, user: str, json_mode: bool, temperature: float) -> str:
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        if "gpt-oss" in self.model:
            # reasoning model: its hidden reasoning also counts in max_tokens, so keep it short
            kwargs["reasoning_effort"] = "low"
        resp = self.client.chat.completions.create(
            model=self.model, temperature=temperature, max_tokens=2500,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    # ---------- 1. query understanding ----------
    def parse_query(self, text: str, genres: list[str]) -> dict | None:
        if not self.available:
            return None
        try:
            raw = self._chat(PARSE_SYSTEM % ", ".join(genres), text, json_mode=True, temperature=0)
            return json.loads(raw)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return None

    # ---------- 2. grounded answer ----------
    def answer(self, user_message: str, profile_summary: str, context: str, language: str,
               history: str = "", info: bool = False) -> str | None:
        if not self.available:
            return None
        prompt = (f"CONVERSATION SO FAR:\n{history or '(start)'}\n\n"
                  f"USER PROFILE: {profile_summary}\n\n"
                  f"USER REQUEST: {user_message}\n\n"
                  f"CONTEXT (retrieved from the catalogue):\n{context or '(empty)'}")
        try:
            return self._chat((INFO_SYSTEM if info else ANSWER_SYSTEM) % language, prompt)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return None


def template_answer(recs: list, language: str) -> str:
    """Offline fallback built only from retrieved data."""
    if not recs:
        return ("Je n'ai trouvé aucun film qui corresponde. Essayez d'élargir les filtres (années, pays, genre)."
                if language == "fr" else
                "I couldn't find a film matching that. Try relaxing the filters (years, country, genre).")
    lines = ["Voici mes recommandations :" if language == "fr" else "Here are my recommendations:"]
    for r in recs:
        why = "; ".join(r.reasons) if r.reasons else ", ".join(r.genres[:3])
        lead = "Je le recommande car" if language == "fr" else "I recommend it because"
        lines.append(f"- {r.title} ({r.year}) [#{r.item_id}] - {lead}: {why}.")
    return "\n".join(lines)


def cited_ids(answer: str) -> list[int]:
    return [int(x) for x in re.findall(r"\[#(\d+)\]", answer)]


def grounding_report(answer: str, allowed_ids: set[int]) -> dict:
    """How many cited films come from the retrieved context (hallucination check)."""
    ids = cited_ids(answer)
    grounded = [i for i in ids if i in allowed_ids]
    return {"cited": len(ids), "grounded": len(grounded),
            "grounding_rate": round(len(grounded) / len(ids), 3) if ids else None,
            "ungrounded_ids": [i for i in ids if i not in allowed_ids]}
