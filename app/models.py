"""Request and response schemas for the API (also used to generate the OpenAPI docs)."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500, description="The user's message")
    session_id: str | None = Field(
        default=None, max_length=100,
        description="Pass the session_id from a previous response to ask follow-up questions",
    )

    model_config = {"json_schema_extra": {"examples": [
        {"message": "Recommend some sci-fi movies from the 90s"},
        {"message": "Who directed it?", "session_id": "3f2c9b1e8a7d4c6e"},
    ]}}


class CastMember(BaseModel):
    name: str
    character: str | None = None


class MovieSummary(BaseModel):
    id: int
    title: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    director: str | None = None
    rating: float | None = Field(default=None, description="TMDB average rating out of 10")
    vote_count: int | None = None
    top_cast: list[str] = Field(default_factory=list)
    overview: str | None = None


class MovieDetail(MovieSummary):
    release_date: str | None = None
    runtime: int | None = Field(default=None, description="Minutes")
    cast: list[CastMember] = Field(default_factory=list)


class QueryInterpretation(BaseModel):
    """How the agent understood the message; returned for transparency and debugging."""
    intent: str
    aspect: str
    movie_title: str | None = None
    genres: list[str] = Field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    min_rating: float | None = None
    actor: str | None = None
    director: str | None = None
    parser: str
    confidence: float
    follow_up: bool = False
    adjusted: str | None = Field(default=None, description="Set when a filter was relaxed, e.g. years beyond the dataset")


class LLMInfo(BaseModel):
    provider: str = Field(description="openai, ollama, or none (template answer)")
    model: str | None = None
    used_fallback: bool = Field(default=False, description="True if the LLM failed and a template answer was used")
    latency_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = Field(
        default=None, description="What these tokens would cost at the configured example prices (a local model is free)")


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    query: QueryInterpretation
    movies: list[MovieSummary] = Field(description="The structured data the answer is based on")
    llm: LLMInfo
    prompt_version: str


class HealthResponse(BaseModel):
    status: str
    movies_loaded: int
    llm_provider: str


def to_summary(row: dict) -> MovieSummary:
    return MovieSummary(
        id=row["id"], title=row["title"], year=row.get("year"), genres=row.get("genres", []),
        director=row.get("director"), rating=row.get("vote_average"), vote_count=row.get("vote_count"),
        top_cast=row.get("top_cast") or [c["name"] for c in row.get("cast", [])[:3]],
        overview=row.get("overview"),
    )


def to_detail(row: dict) -> MovieDetail:
    summary = to_summary(row)
    return MovieDetail(
        **summary.model_dump(), release_date=row.get("release_date"), runtime=row.get("runtime"),
        cast=[CastMember(**c) for c in row.get("cast", [])],
    )