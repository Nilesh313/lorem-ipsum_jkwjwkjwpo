"""Shared test fixtures: a tiny dataset in the same CSV format as TMDB 5000."""

import csv
import json
from pathlib import Path

import pytest

from app.db import connect
from scripts.ingest import ingest

SAMPLE_MOVIES = [
    {
        "id": 27205, "title": "Inception", "release_date": "2010-07-15", "runtime": "148",
        "popularity": "167.58", "vote_average": "8.1", "vote_count": "13752",
        "overview": "A thief who steals secrets through dream-sharing technology is given a final job.",
        "genres": [{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}, {"id": 12, "name": "Adventure"}],
        "cast": [("Leonardo DiCaprio", "Dom Cobb", 0), ("Joseph Gordon-Levitt", "Arthur", 1)],
        "directors": ["Christopher Nolan"],
    },
    {
        "id": 155, "title": "The Dark Knight", "release_date": "2008-07-16", "runtime": "152",
        "popularity": "187.32", "vote_average": "8.2", "vote_count": "12002",
        "overview": "Batman faces the Joker, a criminal mastermind who plunges Gotham into chaos.",
        "genres": [{"id": 18, "name": "Drama"}, {"id": 28, "name": "Action"}, {"id": 80, "name": "Crime"}],
        "cast": [("Christian Bale", "Bruce Wayne", 0), ("Heath Ledger", "Joker", 1)],
        "directors": ["Christopher Nolan"],
    },
    {
        "id": 862, "title": "Toy Story", "release_date": "1995-10-30", "runtime": "81",
        "popularity": "73.64", "vote_average": "7.7", "vote_count": "5269",
        "overview": "A cowboy doll feels threatened when a new space ranger toy arrives.",
        "genres": [{"id": 16, "name": "Animation"}, {"id": 35, "name": "Comedy"}, {"id": 10751, "name": "Family"}],
        "cast": [("Tom Hanks", "Woody", 0), ("Tim Allen", "Buzz Lightyear", 1)],
        "directors": ["John Lasseter"],
    },
]


def write_sample_csvs(folder: Path) -> tuple[Path, Path]:
    movies_path, credits_path = folder / "movies.csv", folder / "credits.csv"

    with movies_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "id", "title", "release_date", "runtime", "popularity",
            "vote_average", "vote_count", "overview", "genres",
        ])
        writer.writeheader()
        for m in SAMPLE_MOVIES:
            writer.writerow({**{k: m[k] for k in writer.fieldnames if k != "genres"}, "genres": json.dumps(m["genres"])})
        # Rows the ingestion must cope with: a missing title, and broken genre JSON.
        writer.writerow({"id": 1, "title": "", "genres": "[]"})
        writer.writerow({"id": 2, "title": "Broken Genres", "release_date": "", "genres": "not json"})

    with credits_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["movie_id", "title", "cast", "crew"])
        writer.writeheader()
        for m in SAMPLE_MOVIES:
            cast = [{"name": n, "character": c, "order": o} for n, c, o in m["cast"]]
            crew = [{"name": d, "job": "Director"} for d in m["directors"]] + [{"name": "Someone", "job": "Editor"}]
            writer.writerow({"movie_id": m["id"], "title": m["title"], "cast": json.dumps(cast), "crew": json.dumps(crew)})

    return movies_path, credits_path


@pytest.fixture
def sample_db_path(tmp_path) -> str:
    """Path to a database file loaded with the sample movies."""
    movies_path, credits_path = write_sample_csvs(tmp_path)
    db_path = str(tmp_path / "sample.db")
    conn = connect(db_path)
    ingest(movies_path, credits_path, conn)
    conn.close()
    return db_path


@pytest.fixture
def repo(sample_db_path):
    from app.repository import MovieRepository
    return MovieRepository(sample_db_path)


class FakeLLM:
    """Stands in for OpenAI/Ollama in tests: returns a canned reply and records prompts."""

    def __init__(self, reply: str = "Here is a friendly answer.", fail: bool = False):
        self.provider, self.model = "fake", "fake-model"
        self.reply, self.fail = reply, fail
        self.calls: list[tuple[str, str, bool]] = []

    def complete(self, system: str, user: str, json_mode: bool = False):
        from app.llm import LLMError, LLMResult
        self.calls.append((system, user, json_mode))
        if self.fail:
            raise LLMError("simulated outage")
        return LLMResult(text=self.reply, provider=self.provider, model=self.model, latency_ms=5,
                         prompt_tokens=100, completion_tokens=20)


@pytest.fixture
def sample_db(tmp_path):
    """A connection to a database loaded with the sample movies."""
    movies_path, credits_path = write_sample_csvs(tmp_path)
    conn = connect(str(tmp_path / "test.db"))
    ingest(movies_path, credits_path, conn)
    yield conn
    conn.close()
