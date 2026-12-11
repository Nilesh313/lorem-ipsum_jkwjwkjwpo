"""FastAPI application: endpoints, dependency wiring, request logging and error handling.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from app.agent import MovieAgent, SessionStore
from app.config import get_settings
from app.intent import QueryParser
from app.llm import build_llm
from app.logging_config import request_id_var, setup_logging
from app.models import ChatRequest, ChatResponse, HealthResponse, MovieDetail, MovieSummary, to_detail, to_summary
from app.repository import MovieRepository, SearchFilters

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    repo = MovieRepository(settings.db_path)
    if repo.movie_count() == 0:
        logger.warning("No movies found in %s. Run: python -m scripts.ingest", settings.db_path)
    llm = build_llm(settings)
    app.state.repo = repo
    app.state.agent = MovieAgent(repo, QueryParser(repo, llm), llm, SessionStore(),
                                 prices_per_1m=(settings.cost_per_1m_input_tokens, settings.cost_per_1m_output_tokens))
    logger.info("Started with %d movies, LLM provider=%s", repo.movie_count(), llm.provider if llm else "none")
    yield


app = FastAPI(
    title="Movie Virtual Agent API",
    version="1.0.0",
    description=(
        "A conversational agent that answers questions about movies. It combines structured "
        "retrieval from a SQLite database (TMDB 5000 dataset) with LLM-generated answers. "
        "Use **POST /chat** for conversation, and the **/movies** endpoints for direct structured access."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request ID (from the X-Request-ID header or a new one) and log timing."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = request_id_var.set(request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info("%s %s -> %d in %dms", request.method, request.url.path, response.status_code,
                    int((time.perf_counter() - start) * 1000))
        return response
    finally:
        request_id_var.reset(token)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def get_agent(request: Request) -> MovieAgent:
    return request.app.state.agent


def get_repo(request: Request) -> MovieRepository:
    return request.app.state.repo


def require_data(repo: MovieRepository = Depends(get_repo)) -> MovieRepository:
    if repo.movie_count() == 0:
        raise HTTPException(503, "Movie database is empty. Run the ingestion script first.")
    return repo


STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def root():
    """The chat web page (a single static file that calls this same API)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(repo: MovieRepository = Depends(get_repo), agent: MovieAgent = Depends(get_agent)):
    """Liveness and readiness: reports whether movie data is loaded and which LLM is configured."""
    count = repo.movie_count()
    return HealthResponse(status="ok" if count else "degraded", movies_loaded=count,
                          llm_provider=agent.llm.provider if agent.llm else "none")


@app.post("/chat", response_model=ChatResponse, tags=["agent"],
          responses={503: {"description": "Database not loaded"}})
def chat(body: ChatRequest, agent: MovieAgent = Depends(get_agent), _: MovieRepository = Depends(require_data)):
    """Send a message to the virtual agent.

    The response contains the natural-language **answer**, how the message was **interpreted**
    (intent and filters), the structured **movies** the answer is based on, and LLM usage details.
    Reuse `session_id` to ask follow-up questions such as "who directed it?".
    """
    return agent.chat(body.message, body.session_id)


@app.get("/movies", response_model=list[MovieSummary], tags=["movies"])
def list_movies(
    q: str | None = Query(None, description="Text to search in titles"),
    genre: list[str] = Query(default_factory=list, description="Genre(s); a movie must match all"),
    year_from: int | None = Query(None, ge=1874, le=2100),
    year_to: int | None = Query(None, ge=1874, le=2100),
    min_rating: float | None = Query(None, ge=0, le=10),
    actor: str | None = None,
    director: str | None = None,
    limit: int = Query(10, ge=1, le=20),
    repo: MovieRepository = Depends(require_data),
):
    """Structured search without the LLM: by title text, or by filters ranked by weighted rating."""
    if q:
        rows = repo.search_titles(q, limit)
    else:
        rows = repo.search(SearchFilters(genres=genre, year_from=year_from, year_to=year_to, min_rating=min_rating,
                                         actor=actor, director=director, limit=limit,
                                         min_votes=5 if (actor or director) else 20))
    return [to_summary(r) for r in rows]


@app.get("/movies/{movie_id}", response_model=MovieDetail, tags=["movies"],
         responses={404: {"description": "Movie not found"}})
def get_movie(movie_id: int, repo: MovieRepository = Depends(require_data)):
    """Full details for one movie, including cast."""
    movie = repo.get_movie(movie_id)
    if movie is None:
        raise HTTPException(404, f"Movie {movie_id} not found")
    return to_detail(movie)


@app.get("/genres", response_model=list[str], tags=["movies"])
def list_genres(repo: MovieRepository = Depends(require_data)):
    return repo.genres


@app.get("/metrics", tags=["system"])
def metrics(agent: MovieAgent = Depends(get_agent)):
    """Basic usage metrics: request counts by intent, LLM calls and fallbacks, tokens and latency."""
    return agent.metrics.snapshot()