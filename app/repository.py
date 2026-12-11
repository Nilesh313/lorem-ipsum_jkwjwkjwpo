"""Structured data access: all SQL lives here.

A new SQLite connection is opened per call. SQLite connections are cheap, and this keeps
the repository safe to use from FastAPI's worker threads without sharing a connection.
"""

import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process
from rapidfuzz.utils import default_process

from app.db import connect

# Weighted rating (the IMDb-style formula): pulls movies with few votes toward the average,
# so a film rated 9.0 from 5 votes doesn't outrank one rated 8.3 from 10,000 votes.
VOTES_PRIOR = 100


def _normalise(text: str) -> str:
    """Lower-case, punctuation to spaces: "Dr. Strangelove or: How..." -> "dr strangelove or how..."."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


@dataclass
class SearchFilters:
    genres: list[str] = field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    min_rating: float | None = None
    actor: str | None = None
    director: str | None = None
    exclude_ids: list[int] = field(default_factory=list)
    min_votes: int = 20
    limit: int = 5


class MovieRepository:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._titles: list[tuple[int, str, int | None, float]] = []
        self._title_lookup: dict[str, int] = {}
        self._titles_in_text: list[tuple[str, int, str]] = []
        self._directors: list[str] = []
        self._actors: list[str] = []
        self._genres: list[str] = []
        self._mean_rating = 6.0
        self.max_year: int | None = None
        self.refresh_cache()

    @contextmanager
    def _conn(self):
        conn = connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    # ---------- lookup caches used by the query parser ----------

    def refresh_cache(self) -> None:
        """Load titles, people and genres into memory for fast fuzzy matching."""
        try:
            with self._conn() as conn:
                rows = conn.execute("SELECT id, title, year, COALESCE(popularity, 0) AS pop FROM movies").fetchall()
                self._titles = [(r["id"], r["title"], r["year"], r["pop"]) for r in rows]
                # Exact lookup by lower-case title; for duplicate titles keep the most popular one.
                self._title_lookup = {}
                for movie_id, title, _, pop in sorted(self._titles, key=lambda t: t[3]):
                    self._title_lookup[title.lower()] = movie_id
                # Normalised titles for spotting a title inside a longer question, longest first.
                # Titles under 6 characters ("Up", "Taken") are skipped: too likely to be ordinary words.
                best: dict[str, tuple[int, str, float]] = {}
                for movie_id, title, _, pop in self._titles:
                    norm = _normalise(title)
                    if len(norm) >= 6 and (norm not in best or pop > best[norm][2]):
                        best[norm] = (movie_id, title, pop)
                self._titles_in_text = sorted(((n, i, t) for n, (i, t, _) in best.items()), key=lambda x: -len(x[0]))

                directors: set[str] = set()
                for (value,) in conn.execute("SELECT DISTINCT director FROM movies WHERE director IS NOT NULL"):
                    directors.update(name.strip() for name in value.split(","))
                self._directors = sorted(directors)
                self._actors = [r[0] for r in conn.execute("SELECT DISTINCT actor_name FROM movie_cast")]
                self._genres = [r[0] for r in conn.execute("SELECT name FROM genres ORDER BY name")]
                mean = conn.execute("SELECT AVG(vote_average) FROM ratings WHERE vote_count > 0").fetchone()[0]
                self._mean_rating = mean or 6.0
                self.max_year = conn.execute("SELECT MAX(year) FROM movies").fetchone()[0]
        except sqlite3.OperationalError:
            # Database not ingested yet; the API reports this through /health.
            self._titles, self._title_lookup, self._directors, self._actors, self._genres = [], {}, [], [], []
            self._titles_in_text = []

    @property
    def genres(self) -> list[str]:
        return list(self._genres)

    def movie_count(self) -> int:
        return len(self._titles)

    def all_titles(self) -> set[str]:
        return {t[1] for t in self._titles}

    def match_title(self, candidate: str, min_score: float = 88) -> tuple[int, str] | None:
        """Find a movie by title: exact (case-insensitive) first, then fuzzy for typos."""
        text = candidate.strip().strip("\"'").lower()
        if not text:
            return None
        if text in self._title_lookup:
            movie_id = self._title_lookup[text]
            return movie_id, self._title_by_id(movie_id)
        if len(text) < 5:  # fuzzy matching on very short strings causes false matches
            return None
        choices = {t[0]: t[1] for t in self._titles}
        best = process.extractOne(text, choices, scorer=fuzz.WRatio, processor=default_process, score_cutoff=min_score)
        if best is None:
            return None
        title, _, movie_id = best
        return movie_id, title

    def find_title_in_text(self, text: str, multi_word_only: bool = False) -> tuple[int, str] | None:
        """Find the longest known title that appears as whole words inside a sentence."""
        padded = f" {_normalise(text)} "
        for norm, movie_id, title in self._titles_in_text:
            if multi_word_only and " " not in norm:
                continue
            if f" {norm} " in padded:
                return movie_id, title
        return None

    def match_person(self, candidate: str, role: str, min_score: float = 80) -> str | None:
        """Match a person's name against directors or actors, tolerating small typos."""
        text = candidate.strip()
        if len(text) < 4:
            return None
        names = self._directors if role == "director" else self._actors
        best = process.extractOne(text, names, scorer=fuzz.token_sort_ratio, processor=default_process,
                                  score_cutoff=min_score)
        return best[0] if best else None

    def count_credits(self, name: str, role: str) -> int:
        """How many movies a person directed (role="director") or acted in (role="actor")."""
        with self._conn() as conn:
            if role == "director":
                sql = "SELECT COUNT(*) FROM movies WHERE (',' || REPLACE(director, ', ', ',') || ',') LIKE ?"
                return conn.execute(sql, (f"%,{name},%",)).fetchone()[0]
            sql = "SELECT COUNT(DISTINCT movie_id) FROM movie_cast WHERE actor_name = ? COLLATE NOCASE"
            return conn.execute(sql, (name,)).fetchone()[0]

    def _title_by_id(self, movie_id: int) -> str:
        return next((t[1] for t in self._titles if t[0] == movie_id), "")

    # ---------- queries ----------

    def get_movie(self, movie_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute(
                """SELECT m.*, r.vote_average, r.vote_count
                   FROM movies m LEFT JOIN ratings r ON r.movie_id = m.id WHERE m.id = ?""",
                (movie_id,),
            ).fetchone()
            if row is None:
                return None
            movie = dict(row)
            movie["genres"] = self._genres_for(conn, [movie_id]).get(movie_id, [])
            movie["cast"] = [
                {"name": r["actor_name"], "character": r["character"]}
                for r in conn.execute(
                    "SELECT actor_name, character FROM movie_cast WHERE movie_id = ? ORDER BY cast_order",
                    (movie_id,),
                )
            ]
            return movie

    def search(self, f: SearchFilters) -> list[dict]:
        """Structured search with optional filters, ranked by weighted rating."""
        where = ["r.vote_count >= :min_votes"]
        params: dict = {"min_votes": f.min_votes, "prior": VOTES_PRIOR, "mean": self._mean_rating,
                        "limit": max(1, min(f.limit, 20))}

        if f.year_from is not None:
            where.append("m.year >= :year_from")
            params["year_from"] = f.year_from
        if f.year_to is not None:
            where.append("m.year <= :year_to")
            params["year_to"] = f.year_to
        if f.min_rating is not None:
            where.append("r.vote_average >= :min_rating")
            params["min_rating"] = f.min_rating
        if f.director:
            # director holds "A, B" for co-directors; wrap in commas so we match whole names only.
            where.append("(',' || REPLACE(m.director, ', ', ',') || ',') LIKE :director")
            params["director"] = f"%,{f.director},%"
        if f.actor:
            where.append("EXISTS (SELECT 1 FROM movie_cast c WHERE c.movie_id = m.id "
                         "AND c.actor_name = :actor COLLATE NOCASE)")
            params["actor"] = f.actor
        if f.genres:
            # The movie must have ALL requested genres ("crime drama" = Crime AND Drama).
            placeholders = ", ".join(f":g{i}" for i in range(len(f.genres)))
            where.append(f"""m.id IN (
                SELECT mg.movie_id FROM movie_genres mg JOIN genres g ON g.id = mg.genre_id
                WHERE g.name COLLATE NOCASE IN ({placeholders})
                GROUP BY mg.movie_id HAVING COUNT(DISTINCT g.id) = :genre_count)""")
            params.update({f"g{i}": g for i, g in enumerate(f.genres)})
            params["genre_count"] = len(f.genres)
        if f.exclude_ids:
            placeholders = ", ".join(f":x{i}" for i in range(len(f.exclude_ids)))
            where.append(f"m.id NOT IN ({placeholders})")
            params.update({f"x{i}": x for i, x in enumerate(f.exclude_ids)})

        sql = f"""
            SELECT m.id, m.title, m.year, m.director, m.overview, r.vote_average, r.vote_count,
                   (r.vote_count * 1.0 / (r.vote_count + :prior)) * r.vote_average
                 + (:prior * 1.0 / (r.vote_count + :prior)) * :mean AS score
            FROM movies m JOIN ratings r ON r.movie_id = m.id
            WHERE {' AND '.join(where)}
            ORDER BY score DESC, r.vote_count DESC
            LIMIT :limit"""
        with self._conn() as conn:
            rows = [dict(r) for r in conn.execute(sql, params)]
            return self._attach_details(conn, rows)

    def similar_to(self, movie_id: int, limit: int = 5) -> list[dict]:
        """Movies sharing the most genres with the given movie, then by weighted rating."""
        sql = """
            WITH ref AS (SELECT genre_id FROM movie_genres WHERE movie_id = :id)
            SELECT m.id, m.title, m.year, m.director, m.overview, r.vote_average, r.vote_count,
                   COUNT(mg.genre_id) AS shared_genres,
                   (r.vote_count * 1.0 / (r.vote_count + :prior)) * r.vote_average
                 + (:prior * 1.0 / (r.vote_count + :prior)) * :mean AS score
            FROM movies m
            JOIN ratings r ON r.movie_id = m.id
            JOIN movie_genres mg ON mg.movie_id = m.id AND mg.genre_id IN (SELECT genre_id FROM ref)
            WHERE m.id != :id AND r.vote_count >= 20
            GROUP BY m.id
            ORDER BY shared_genres DESC, score DESC
            LIMIT :limit"""
        params = {"id": movie_id, "prior": VOTES_PRIOR, "mean": self._mean_rating, "limit": max(1, min(limit, 20))}
        with self._conn() as conn:
            rows = [dict(r) for r in conn.execute(sql, params)]
            return self._attach_details(conn, rows)

    def search_titles(self, query: str, limit: int = 10) -> list[dict]:
        """Simple title search for the /movies/search endpoint."""
        with self._conn() as conn:
            rows = [dict(r) for r in conn.execute(
                """SELECT m.id, m.title, m.year, m.director, m.overview, r.vote_average, r.vote_count
                   FROM movies m LEFT JOIN ratings r ON r.movie_id = m.id
                   WHERE m.title LIKE :q COLLATE NOCASE
                   ORDER BY r.vote_count DESC LIMIT :limit""",
                {"q": f"%{query}%", "limit": max(1, min(limit, 50))},
            )]
            return self._attach_details(conn, rows)

    # ---------- helpers ----------

    def _attach_details(self, conn: sqlite3.Connection, rows: list[dict]) -> list[dict]:
        """Add genres and the top 3 actors to each result in two queries (avoids N+1 queries)."""
        if not rows:
            return rows
        ids = [r["id"] for r in rows]
        genres = self._genres_for(conn, ids)
        placeholders = ", ".join("?" * len(ids))
        cast: dict[int, list[str]] = {}
        for r in conn.execute(
            f"SELECT movie_id, actor_name FROM movie_cast WHERE movie_id IN ({placeholders}) "
            f"AND cast_order < 3 ORDER BY movie_id, cast_order", ids,
        ):
            cast.setdefault(r["movie_id"], []).append(r["actor_name"])
        for row in rows:
            row["genres"] = genres.get(row["id"], [])
            row["top_cast"] = cast.get(row["id"], [])
            row.pop("score", None)
            row.pop("shared_genres", None)
        return rows

    @staticmethod
    def _genres_for(conn: sqlite3.Connection, ids: list[int]) -> dict[int, list[str]]:
        placeholders = ", ".join("?" * len(ids))
        result: dict[int, list[str]] = {}
        for r in conn.execute(
            f"SELECT mg.movie_id, g.name FROM movie_genres mg JOIN genres g ON g.id = mg.genre_id "
            f"WHERE mg.movie_id IN ({placeholders}) ORDER BY g.name", ids,
        ):
            result.setdefault(r["movie_id"], []).append(r["name"])
        return result
