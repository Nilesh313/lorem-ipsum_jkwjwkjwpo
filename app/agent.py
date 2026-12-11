"""The virtual agent: parse the message, retrieve structured data, generate a grounded answer.

    message -> QueryParser -> MovieRepository (SQL) -> LLM (or template) -> ChatResponse

The LLM only phrases the answer. Which movies are returned, and every fact about them, comes
from the database, so the response also includes the structured results it was based on.
"""

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict

from app.intent import Aspect, Intent, ParsedQuery, QueryParser
from app.llm import LLMClient, LLMError
from app.metrics import Metrics
from app.models import ChatResponse, LLMInfo, QueryInterpretation, to_summary
from app.prompts import ANSWER_SYSTEM_PROMPT, ANSWER_USER_TEMPLATE, PROMPT_VERSION
from app.repository import MovieRepository, SearchFilters

logger = logging.getLogger(__name__)

HELP_TEXT = (
    "Hi! I can answer questions about movies. Try things like: "
    "\"Tell me about Inception\", \"Who directed The Dark Knight?\", "
    "\"Recommend sci-fi movies from the 90s\", \"Tom Hanks movies\" or \"Movies like Toy Story\"."
)
UNKNOWN_TEXT = (
    "Sorry, I didn't understand that as a movie question. I can tell you about a specific movie, "
    "or recommend movies by genre, year, rating, actor or director. For example: "
    "\"Recommend action movies from 2012\" or \"What is Titanic about?\""
)


class SessionStore:
    """Remembers the last movie discussed per session, for follow-ups like "who directed it?".

    In memory and bounded for the proof of concept; in production this would live in Redis
    with an expiry so it works across several API instances.
    """

    def __init__(self, max_sessions: int = 1000):
        self._data: OrderedDict[str, int] = OrderedDict()
        self._max = max_sessions
        self._lock = threading.Lock()

    def get(self, session_id: str) -> int | None:
        with self._lock:
            return self._data.get(session_id)

    def set(self, session_id: str, movie_id: int) -> None:
        with self._lock:
            self._data[session_id] = movie_id
            self._data.move_to_end(session_id)
            while len(self._data) > self._max:
                self._data.popitem(last=False)


class MovieAgent:
    def __init__(self, repo: MovieRepository, parser: QueryParser, llm: LLMClient | None,
                 sessions: SessionStore | None = None, metrics: Metrics | None = None,
                 prices_per_1m: tuple[float, float] = (0.15, 0.60)):
        self.repo = repo
        self.prices_per_1m = prices_per_1m   # (input, output) USD per million tokens, for the estimate
        self.parser = parser
        self.llm = llm
        self.sessions = sessions or SessionStore()
        self.metrics = metrics or Metrics()

    def chat(self, message: str, session_id: str | None = None) -> ChatResponse:
        start = time.perf_counter()
        session_id = session_id or uuid.uuid4().hex[:16]

        query = self.parser.parse(message, last_movie_id=self.sessions.get(session_id))
        movies = self._retrieve(query)
        if query.intent in (Intent.MOVIE_INFO, Intent.SIMILAR) and query.movie_id:
            self.sessions.set(session_id, query.movie_id)
        if query.follow_up and movies:
            query.movie_title = movies[0]["title"]

        answer, llm_info, llm_called = self._answer(message, query, movies)

        latency_ms = int((time.perf_counter() - start) * 1000)
        self.metrics.record(query.intent.value, query.parser, len(movies), latency_ms, llm_called,
                            llm_info.used_fallback, llm_info.prompt_tokens, llm_info.completion_tokens,
                            llm_info.estimated_cost_usd)
        logger.info("chat intent=%s parser=%s confidence=%.2f movies=%d provider=%s fallback=%s latency_ms=%d",
                    query.intent.value, query.parser, query.confidence, len(movies), llm_info.provider,
                    llm_info.used_fallback, latency_ms)

        return ChatResponse(
            session_id=session_id,
            answer=answer,
            query=interpretation(query),
            movies=[to_summary(m) for m in movies],
            llm=llm_info,
            prompt_version=PROMPT_VERSION,
        )

    # ---------- retrieval ----------

    def _retrieve(self, q: ParsedQuery) -> list[dict]:
        if q.intent == Intent.MOVIE_INFO and q.movie_id:
            movie = self.repo.get_movie(q.movie_id)
            return [movie] if movie else []
        if q.intent == Intent.SIMILAR and q.movie_id:
            return self.repo.similar_to(q.movie_id, limit=q.limit)
        if q.intent == Intent.RECOMMEND:
            filters = SearchFilters(
                genres=q.genres, year_from=q.year_from, year_to=q.year_to, min_rating=q.min_rating,
                actor=q.actor, director=q.director, limit=q.limit,
                # A person's filmography shouldn't hide their less-voted films.
                min_votes=5 if (q.actor or q.director) else 20,
            )
            movies = self.repo.search(filters)
            latest = self.repo.max_year
            if not movies and latest and q.year_from and q.year_from > latest:
                # The dataset ends before the requested years ("action movies from 2020"):
                # show the most recent matches instead, and say so in the answer.
                filters.year_from, filters.year_to = latest - 2, latest
                movies = self.repo.search(filters)
                if movies:
                    q.adjusted = (f"The dataset only includes films up to {latest}, so these are the most "
                                  f"recent matches ({latest - 2}-{latest}) instead of {describe_years(q)}.")
            return movies
        return []

    # ---------- answer generation ----------

    def _answer(self, message: str, q: ParsedQuery, movies: list[dict]) -> tuple[str, LLMInfo, bool]:
        provider = self.llm.provider if self.llm else "none"
        model = self.llm.model if self.llm else None

        if q.intent == Intent.GREETING:
            return HELP_TEXT, LLMInfo(provider="none"), False
        if q.intent == Intent.UNKNOWN:
            return UNKNOWN_TEXT, LLMInfo(provider="none"), False
        if not movies:
            # No data means nothing to ground an answer on, so don't call the LLM (avoids made-up answers).
            return no_results_text(q), LLMInfo(provider="none"), False
        if self.llm is None:
            return template_answer(q, movies), LLMInfo(provider="none"), False

        prompt = build_prompt(message, q, movies)
        try:
            result = self.llm.complete(ANSWER_SYSTEM_PROMPT, prompt)
        except LLMError as err:
            logger.warning("LLM answer failed, using template answer: %s", err)
            return template_answer(q, movies), LLMInfo(provider=provider, model=model, used_fallback=True), True

        return result.text, LLMInfo(
            provider=result.provider, model=result.model, latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
            total_tokens=(result.prompt_tokens or 0) + (result.completion_tokens or 0)
            if result.prompt_tokens is not None else None,
            estimated_cost_usd=estimate_cost_usd(result.prompt_tokens, result.completion_tokens, self.prices_per_1m),
        ), True


# ---------- prompt context and template answers ----------

def estimate_cost_usd(prompt_tokens: int | None, completion_tokens: int | None,
                      prices_per_1m: tuple[float, float]) -> float | None:
    """Tokens times price per million. None when the model reported no token counts."""
    if prompt_tokens is None:
        return None
    input_price, output_price = prices_per_1m
    return round((prompt_tokens * input_price + (completion_tokens or 0) * output_price) / 1_000_000, 8)


def interpretation(q: ParsedQuery) -> QueryInterpretation:
    return QueryInterpretation(**q.model_dump(exclude={"movie_id", "limit"}) |
                               {"intent": q.intent.value, "aspect": q.aspect.value})


def build_prompt(message: str, q: ParsedQuery, movies: list[dict]) -> str:
    return ANSWER_USER_TEMPLATE.format(question=message, task=describe_task(q, movies),
                                       context=build_context(q, movies))


def build_context(q: ParsedQuery, movies: list[dict]) -> str:
    """Compact JSON of only the fields the answer needs (fewer tokens, less room to drift)."""
    if q.intent == Intent.MOVIE_INFO:
        m = movies[0]
        data = {
            "title": m["title"], "year": m.get("year"), "genres": m.get("genres"), "director": m.get("director"),
            "rating": m.get("vote_average"), "votes": m.get("vote_count"), "runtime_minutes": m.get("runtime"),
            "cast": [c["name"] + (f" as {c['character']}" if c.get("character") else "") for c in m.get("cast", [])[:6]],
            "overview": m.get("overview"),
        }
    else:
        data = [
            {"rank": i + 1, "title": m["title"], "year": m.get("year"), "genres": m.get("genres"),
             "director": m.get("director"), "rating": m.get("vote_average"), "starring": m.get("top_cast"),
             "overview": (m.get("overview") or "")[:220]}
            for i, m in enumerate(movies)
        ]
    return json.dumps(data, ensure_ascii=False)


def describe_years(q: ParsedQuery) -> str:
    if q.year_from and q.year_to:
        return str(q.year_from) if q.year_from == q.year_to else f"{q.year_from}-{q.year_to}"
    return f"{q.year_from} onwards" if q.year_from else f"up to {q.year_to}"


def describe_filters(q: ParsedQuery) -> str:
    parts = []
    if q.genres:
        parts.append(" / ".join(q.genres).lower())
    parts.append("movies")
    if q.year_from and q.year_to:
        parts.append(f"from {q.year_from}" if q.year_from == q.year_to else f"from {q.year_from}-{q.year_to}")
    elif q.year_from:
        parts.append(f"from {q.year_from} onwards")
    elif q.year_to:
        parts.append(f"up to {q.year_to}")
    if q.director:
        parts.append(f"directed by {q.director}")
    if q.actor:
        parts.append(f"starring {q.actor}")
    if q.min_rating:
        parts.append(f"rated {q.min_rating:g}+")
    return " ".join(parts)


def describe_task(q: ParsedQuery, movies: list[dict]) -> str:
    if q.intent == Intent.MOVIE_INFO:
        focus = "a short general overview" if q.aspect == Aspect.GENERAL else f"the {q.aspect.value}"
        return f"Answer the question about this movie, focusing on {focus}."
    if q.intent == Intent.SIMILAR:
        return f"Recommend these movies as similar to {q.movie_title} (they share genres). Keep the given order."
    task = f"Recommend these {describe_filters(q)}. They are already ranked best first; keep that order."
    if q.adjusted:
        task += f" Start by telling the user: {q.adjusted}"
    return task


def _fmt(m: dict) -> str:
    return f"{m['title']} ({m['year']})" if m.get("year") else m["title"]


def _rating(m: dict) -> str:
    if m.get("vote_average") is None:
        return "no rating"
    return f"{m['vote_average']:.1f}/10 from {m.get('vote_count') or 0:,} votes"


def template_answer(q: ParsedQuery, movies: list[dict]) -> str:
    """Deterministic answer from the data alone: used without an LLM, or if the LLM fails."""
    if q.intent == Intent.MOVIE_INFO:
        m = movies[0]
        cast = [c["name"] for c in m.get("cast", [])[:3]]
        if q.aspect == Aspect.DIRECTOR:
            return f"{_fmt(m)} was directed by {m.get('director') or 'an unknown director'}."
        if q.aspect == Aspect.CAST:
            return f"{_fmt(m)} stars {', '.join(cast) or 'an unknown cast'}."
        if q.aspect == Aspect.RATING:
            return f"{_fmt(m)} is rated {_rating(m)} on TMDB."
        if q.aspect == Aspect.YEAR:
            return f"{m['title']} was released {('on ' + m['release_date']) if m.get('release_date') else 'in an unknown year'}."
        if q.aspect == Aspect.PLOT and m.get("overview"):
            return f"{_fmt(m)}: {m['overview']}"
        genres = "/".join(m.get("genres", [])).lower()
        article = "an" if genres[:1] in tuple("aeiou") else "a"
        text = f"{_fmt(m)} is {article} {genres} film" if genres else f"{_fmt(m)} is a film"
        if m.get("director"):
            text += f" directed by {m['director']}"
        if cast:
            text += f", starring {', '.join(cast)}"
        text += f". It's rated {_rating(m)}."
        if m.get("overview"):
            text += f" {m['overview']}"
        return text

    intro = (f"Here are some movies like {q.movie_title}:" if q.intent == Intent.SIMILAR
             else f"Here are some {describe_filters(q)} you might enjoy:")
    if q.adjusted:
        intro = f"{q.adjusted} Here are some you might enjoy:"
    lines = [f"{i + 1}. {_fmt(m)} - {_rating(m)}" + (f", directed by {m['director']}" if m.get("director") else "")
             for i, m in enumerate(movies)]
    return "\n".join([intro, *lines])


def no_results_text(q: ParsedQuery) -> str:
    if q.intent == Intent.MOVIE_INFO:
        return "Sorry, I couldn't find that movie in the database."
    return (f"I couldn't find any {describe_filters(q)} in the dataset. Note that it covers films released "
            f"up to around 2016. Try widening the years or removing a filter.")