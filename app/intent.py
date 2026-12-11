"""Query understanding: turn a user message into an intent plus structured filters.

Approach: fast, predictable rules first (regex + fuzzy matching against values that really
exist in the database). Only when the rules can't classify the message is an LLM asked to
extract the same structure as JSON, which is then validated and matched against the
database in exactly the same way. The LLM never produces SQL.
"""

import json
import logging
import re
from enum import Enum

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.llm import LLMClient, LLMError
from app.prompts import PARSER_SYSTEM_PROMPT
from app.repository import MovieRepository

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    MOVIE_INFO = "movie_info"   # facts about one movie
    RECOMMEND = "recommend"     # find movies matching filters
    SIMILAR = "similar"         # movies like a given movie
    GREETING = "greeting"
    UNKNOWN = "unknown"


class Aspect(str, Enum):
    GENERAL = "general"
    PLOT = "plot"
    DIRECTOR = "director"
    CAST = "cast"
    RATING = "rating"
    YEAR = "year"


class ParsedQuery(BaseModel):
    intent: Intent = Intent.UNKNOWN
    aspect: Aspect = Aspect.GENERAL
    movie_id: int | None = None
    movie_title: str | None = None
    genres: list[str] = Field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    min_rating: float | None = None
    actor: str | None = None
    director: str | None = None
    limit: int = 5
    confidence: float = 0.0
    parser: str = "rules"       # "rules" or "llm"
    follow_up: bool = False     # resolved using the previous turn's movie
    adjusted: str | None = None  # set when retrieval had to relax a filter (explained to the user)


class LLMExtraction(BaseModel):
    """The JSON shape the LLM fallback must return. Validated before use."""
    intent: str = "unknown"
    title: str | None = None
    genres: list[str] = Field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    min_rating: float | None = None
    actor: str | None = None
    director: str | None = None

    @field_validator("genres", mode="before")
    @classmethod
    def null_means_no_genres(cls, value):
        # Small local models often send "genres": null instead of []. Same meaning, so accept it.
        return value or []

    @field_validator("intent", mode="before")
    @classmethod
    def null_means_unknown(cls, value):
        return value or "unknown"


# Everyday words mapped to TMDB genre names.
GENRE_SYNONYMS = {
    "sci-fi": ["Science Fiction"], "sci fi": ["Science Fiction"], "scifi": ["Science Fiction"],
    "science fiction": ["Science Fiction"], "romcom": ["Romance", "Comedy"], "rom-com": ["Romance", "Comedy"],
    "romantic comedy": ["Romance", "Comedy"], "romantic": ["Romance"], "animated": ["Animation"],
    "cartoon": ["Animation"], "funny": ["Comedy"], "comedies": ["Comedy"], "scary": ["Horror"],
    "kids": ["Family"], "documentaries": ["Documentary"], "mysteries": ["Mystery"],
    "historical": ["History"], "superhero": ["Action"], "musicals": ["Music"],
}

RECOMMEND_CUES = re.compile(
    r"\b(recommend|suggest|show me|find|list|movies|films|something to watch|what should i watch|"
    r"best|top|good|great)\b")
GREETING = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))\b[\s!.,]*\w*[\s!.]*$")
PRONOUN = re.compile(r"\b(it|that movie|this movie|that film|this film|that one|this one)\b")

ASPECT_PATTERNS = [
    (Aspect.DIRECTOR, re.compile(r"\b(who directed|director of|directed)\b")),
    (Aspect.CAST, re.compile(r"\b(who (stars|starred|acts|acted|is|was|worked|appeared|played) in|cast of|cast|"
                             r"actors?|actress(es)?|starring in|starred in)\b")),
    (Aspect.RATING, re.compile(r"\b(how good|rating|rated|score|worth watching|is .+ good)\b")),
    (Aspect.YEAR, re.compile(r"\b(when was|what year|release date|released)\b")),
    (Aspect.PLOT, re.compile(r"\b(plot|storyline|summary|synopsis|what happens|what(?:'s| is) .+ about)\b")),
]

TITLE_PATTERNS = [
    re.compile(r"(?:tell me (?:more )?about|what is|what's|whats|info(?:rmation)? (?:on|about)|details (?:on|about|of)|"
               r"describe|plot of|summary of|synopsis of|story of)\s+(?:the (?:movie|film)\s+)?(?P<title>.+?)"
               r"(?:\s+about)?\s*[?.!]*$"),
    re.compile(r"(?:(?:which|what) (?:actors?|actress(?:es)?|stars?) (?:worked|acted|appeared|starred|played|were|was|are|is) in|"
               r"who (?:worked|appeared|played|was) in|actors? (?:in|of)|"
               r"who directed|director of|who (?:stars|starred|acts|acted|is) in|cast of|rating of|"
               r"how good is|is|when was|what year was)\s+(?:the (?:movie|film)\s+)?(?P<title>.+?)"
               r"(?:\s+(?:good|worth watching|released|made|rated))?\s*[?.!]*$"),
]
SIMILAR_PATTERN = re.compile(r"(?:movies?|films?|something|anything)?\s*(?:like|similar to)\s+(?P<title>.+?)\s*[?.!]*$")

STOP = r"(?=\s+(?:from|in|after|before|since|between|with|starring|featuring|rated|that|which|and|or)\b|[?.!,]|$)"
DIRECTOR_PATTERN = re.compile(r"(?:directed by|director|made by)\s+(?P<name>[a-z][a-z .'\-]+?)" + STOP)
ACTOR_PATTERN = re.compile(r"(?:starring|with|featuring|acted by|played by)\s+(?P<name>[a-z][a-z .'\-]+?)" + STOP)
NAME_MOVIES_PATTERN = re.compile(
    r"^(?:recommend |suggest |show me |list |find )?(?:some |good |the best |best )?"
    r"(?P<name>[a-z][a-z .'\-]+?)\s+(?:movies|films)\b")


class QueryParser:
    def __init__(self, repo: MovieRepository, llm: LLMClient | None = None):
        self.repo = repo
        self.llm = llm

    def parse(self, message: str, last_movie_id: int | None = None) -> ParsedQuery:
        text = re.sub(r"\s+", " ", message.strip().lower())
        result = self._parse_rules(text, last_movie_id)
        # Only ask the LLM when there are real words to interpret: blank or punctuation-only
        # messages ("   ", "?!?!") can't be movie questions, so skip the slow, paid call.
        has_words = len(re.findall(r"[a-z]", text)) >= 3
        if result.intent == Intent.UNKNOWN and self.llm is not None and has_words:
            llm_result = self._parse_with_llm(message)
            if llm_result is not None and llm_result.intent != Intent.UNKNOWN:
                return llm_result
        return result

    # ---------- rules ----------

    def _parse_rules(self, text: str, last_movie_id: int | None) -> ParsedQuery:
        q = ParsedQuery()

        if GREETING.match(text):
            q.intent, q.confidence = Intent.GREETING, 0.95
            return q

        q.aspect = self._detect_aspect(text)

        # 1. "movies like X" -> similar
        similar = SIMILAR_PATTERN.search(text)
        if similar and (match := self.repo.match_title(similar.group("title"))):
            q.intent, q.confidence = Intent.SIMILAR, 0.9
            q.movie_id, q.movie_title = match
            q.limit = self._parse_limit(text)
            return q

        # 2. Questions about one movie. If the message also looks like a search
        #    ("what is a good comedy from 2010"), only accept a near-exact title match.
        # Words inside a known multi-word title ("Star Wars") must not be read as filters ("war").
        filter_text = self._remove_titles(text)
        looks_like_search = bool(re.search(r"\b(movies|films|recommend|suggest)\b", filter_text)
                                 or self._find_genres(filter_text))
        min_score = 95 if looks_like_search else 88
        for pattern in TITLE_PATTERNS:
            m = pattern.search(text)
            candidate = self._clean_title(m.group("title")) if m else ""
            if not candidate or PRONOUN.fullmatch(candidate):
                continue
            if match := self.repo.match_title(candidate, min_score=min_score):
                q.intent, q.confidence = Intent.MOVIE_INFO, 0.9
                q.movie_id, q.movie_title = match
                return q

        # 2b. A specific question ("which actor worked in star wars") that mentions a known title anywhere.
        if q.aspect != Aspect.GENERAL and (match := self.repo.find_title_in_text(text)):
            q.intent, q.confidence = Intent.MOVIE_INFO, 0.85
            q.movie_id, q.movie_title = match
            return q

        # 3. Follow-up about the previous movie ("who directed it?")
        if last_movie_id is not None and PRONOUN.search(text) and q.aspect != Aspect.GENERAL:
            q.intent, q.confidence, q.follow_up = Intent.MOVIE_INFO, 0.8, True
            q.movie_id = last_movie_id
            return q

        # 4. Filters for recommendations
        q.genres = self._find_genres(filter_text)
        q.year_from, q.year_to = self._parse_years(filter_text)
        q.min_rating = self._parse_rating(text)
        q.limit = self._parse_limit(text)
        q.director, q.actor = self._find_people(text)

        has_filters = any([q.genres, q.year_from, q.year_to, q.min_rating, q.actor, q.director])
        if has_filters or RECOMMEND_CUES.search(text):
            q.intent = Intent.RECOMMEND
            q.confidence = 0.85 if has_filters else 0.6
            return q

        # 5. The whole message might just be a title ("Inception")
        if match := self.repo.match_title(self._clean_title(text), min_score=92):
            q.intent, q.confidence = Intent.MOVIE_INFO, 0.75
            q.movie_id, q.movie_title = match
            return q

        q.confidence = 0.2
        return q

    def _remove_titles(self, text: str) -> str:
        """Blank out any multi-word movie title found in the text."""
        match = self.repo.find_title_in_text(text, multi_word_only=True)
        if not match:
            return text
        words = re.sub(r"[^a-z0-9]+", " ", match[1].lower()).split()
        return re.sub(r"\b" + r"\W+".join(map(re.escape, words)) + r"\b", " ", text)

    @staticmethod
    def _clean_title(raw: str) -> str:
        title = re.sub(r"\(\d{4}\)", "", raw)
        return title.strip(" ?.!\"'")

    @staticmethod
    def _detect_aspect(text: str) -> Aspect:
        for aspect, pattern in ASPECT_PATTERNS:
            if pattern.search(text):
                return aspect
        return Aspect.GENERAL

    def _find_genres(self, text: str) -> list[str]:
        found: list[str] = []
        remaining = text
        phrases = {g.lower(): [g] for g in self.repo.genres}
        phrases.update({k: [g for g in v if g in self.repo.genres] for k, v in GENRE_SYNONYMS.items()})
        for phrase in sorted(phrases, key=len, reverse=True):  # longest first: "science fiction" before "fiction"
            pattern = rf"\b{re.escape(phrase)}s?\b"
            if re.search(pattern, remaining):
                found.extend(g for g in phrases[phrase] if g not in found)
                remaining = re.sub(pattern, " ", remaining)
        return found

    @staticmethod
    def _parse_years(text: str) -> tuple[int | None, int | None]:
        if m := re.search(r"between (\d{4}) and (\d{4})", text):
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            return a, b
        if m := re.search(r"\b(\d{4})s\b", text):
            start = int(m.group(1)) // 10 * 10
            return start, start + 9
        if m := re.search(r"\b(?:the )?'?(\d)0'?s\b", text):
            decade = int(m.group(1)) * 10
            start = 1900 + decade if decade >= 30 else 2000 + decade
            return start, start + 9
        if m := re.search(r"\bafter (\d{4})\b", text):
            return int(m.group(1)) + 1, None
        if m := re.search(r"\bsince (\d{4})\b", text):
            return int(m.group(1)), None
        if m := re.search(r"\bbefore (\d{4})\b", text):
            return None, int(m.group(1)) - 1
        if m := re.search(r"\b(19\d{2}|20\d{2})\b", text):
            year = int(m.group(1))
            return year, year
        return None, None

    @staticmethod
    def _parse_rating(text: str) -> float | None:
        if m := re.search(r"(?:above|over|at least|more than|higher than|>=?)\s*(\d+(?:\.\d)?)", text):
            value = float(m.group(1))
            if 0 <= value <= 10:
                return value
        if re.search(r"\b(highly rated|top rated|top-rated|critically acclaimed|acclaimed)\b", text):
            return 7.0
        return None

    @staticmethod
    def _parse_limit(text: str) -> int:
        if m := re.search(r"\b(?:top|best)\s+(\d{1,2})\b", text) or re.search(r"\b(\d{1,2})\s+(?:movies|films|recommendations)\b", text):
            return max(1, min(int(m.group(1)), 20))
        return 5

    def _find_people(self, text: str) -> tuple[str | None, str | None]:
        director = actor = None
        if m := DIRECTOR_PATTERN.search(text):
            director = self.repo.match_person(m.group("name"), "director")
        if m := ACTOR_PATTERN.search(text):
            actor = self.repo.match_person(m.group("name"), "actor")
        if not director and not actor and (m := NAME_MOVIES_PATTERN.search(text)):
            name = m.group("name")
            if not self._find_genres(name):  # "action movies" is a genre, not a person
                as_director = self.repo.match_person(name, "director", min_score=90)
                as_actor = self.repo.match_person(name, "actor", min_score=90)
                if as_director and as_actor:
                    # Some people both act and direct (Tom Hanks directed Larry Crowne):
                    # use the role they have more films in.
                    if self.repo.count_credits(as_actor, "actor") >= self.repo.count_credits(as_director, "director"):
                        actor = as_actor
                    else:
                        director = as_director
                else:
                    director, actor = as_director, as_actor
        return director, actor

    # ---------- LLM fallback ----------

    def _parse_with_llm(self, message: str) -> ParsedQuery | None:
        """Ask the LLM to extract filters as JSON, then validate and resolve them against the DB."""
        system = PARSER_SYSTEM_PROMPT.format(genres=", ".join(self.repo.genres))
        try:
            result = self.llm.complete(system, message, json_mode=True)
            data = LLMExtraction.model_validate(_extract_json(result.text))
        except (LLMError, ValidationError, ValueError) as err:
            logger.warning("LLM query parsing failed: %s", err)
            return None

        q = ParsedQuery(parser="llm", confidence=0.7)
        if data.intent in ("movie_info", "similar") and data.title:
            if match := self.repo.match_title(data.title):
                q.intent = Intent.MOVIE_INFO if data.intent == "movie_info" else Intent.SIMILAR
                q.movie_id, q.movie_title = match
                q.aspect = self._detect_aspect(message.lower())
                return q

        q.genres = [g for g in self.repo.genres if g.lower() in {x.lower() for x in data.genres}]
        q.year_from, q.year_to, q.min_rating = data.year_from, data.year_to, data.min_rating
        q.director = self.repo.match_person(data.director, "director") if data.director else None
        q.actor = self.repo.match_person(data.actor, "actor") if data.actor else None
        if data.intent == "recommend" or any([q.genres, q.year_from, q.year_to, q.director, q.actor]):
            q.intent = Intent.RECOMMEND
        return q


def _extract_json(text: str) -> dict:
    """Parse JSON from an LLM reply, tolerating extra text around the object."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object in LLM reply")
    return json.loads(text[start:end + 1])
