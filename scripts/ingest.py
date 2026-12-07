"""Load the TMDB 5000 dataset (movies + credits CSVs) into the local SQLite database.

Usage:
    python -m scripts.ingest --movies data/tmdb_5000_movies.csv --credits data/tmdb_5000_credits.csv

Re-running the script replaces all existing data, so it is safe to run more than once.
"""

import argparse
import csv
import json
import logging
import sqlite3
from pathlib import Path

from app.config import get_settings
from app.db import connect, init_schema

logger = logging.getLogger("ingest")

# Cast and crew columns hold large JSON strings, above csv's default field limit.
csv.field_size_limit(1_000_000_000)


def parse_json_list(raw: str, field: str, movie_id: str) -> list[dict]:
    """Parse a JSON-encoded list column; return [] (and warn) if it is empty or invalid."""
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Invalid JSON in %s for movie %s; skipping that field", field, movie_id)
        return []
    return value if isinstance(value, list) else []


def to_int(raw: str | None) -> int | None:
    try:
        return int(float(raw)) if raw not in (None, "") else None
    except ValueError:
        return None


def to_float(raw: str | None) -> float | None:
    try:
        return float(raw) if raw not in (None, "") else None
    except ValueError:
        return None


def extract_year(release_date: str | None) -> int | None:
    """'2010-07-15' -> 2010."""
    if release_date and len(release_date) >= 4 and release_date[:4].isdigit():
        return int(release_date[:4])
    return None


def extract_directors(crew: list[dict]) -> str | None:
    """Comma-separated director names, in the order they appear, without duplicates."""
    names: list[str] = []
    for member in crew:
        name = member.get("name")
        if member.get("job") == "Director" and name and name not in names:
            names.append(name)
    return ", ".join(names) or None


def top_cast(cast: list[dict], limit: int) -> list[tuple[str, str | None, int]]:
    """The first `limit` billed actors as (name, character, order)."""
    ordered = sorted(cast, key=lambda c: c.get("order", 10_000))
    return [
        (c["name"], c.get("character") or None, c.get("order", i))
        for i, c in enumerate(ordered[:limit])
        if c.get("name")
    ]


def load_credits(path: Path) -> dict[str, dict]:
    """Map movie_id -> {"cast": [...], "crew": [...]}."""
    credits: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            movie_id = row["movie_id"]
            credits[movie_id] = {
                "cast": parse_json_list(row.get("cast", ""), "cast", movie_id),
                "crew": parse_json_list(row.get("crew", ""), "crew", movie_id),
            }
    return credits


def ingest(movies_csv: Path, credits_csv: Path, conn: sqlite3.Connection, cast_limit: int = 10) -> dict:
    """Load both CSVs into the database in a single transaction. Returns row counts."""
    credits = load_credits(credits_csv)
    counts = {"movies": 0, "skipped": 0, "genres": 0, "cast": 0}

    with conn:  # one transaction: everything is loaded, or nothing is
        init_schema(conn)
        for table in ("movie_cast", "movie_genres", "ratings", "movies", "genres"):
            conn.execute(f"DELETE FROM {table}")

        with movies_csv.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                movie_id = to_int(row.get("id"))
                title = (row.get("title") or "").strip()
                if movie_id is None or not title:
                    counts["skipped"] += 1
                    continue

                credit = credits.get(str(movie_id), {"cast": [], "crew": []})
                conn.execute(
                    """INSERT INTO movies (id, title, year, release_date, overview, director, runtime, popularity)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        movie_id,
                        title,
                        extract_year(row.get("release_date")),
                        row.get("release_date") or None,
                        (row.get("overview") or "").strip() or None,
                        extract_directors(credit["crew"]),
                        to_int(row.get("runtime")),
                        to_float(row.get("popularity")),
                    ),
                )

                for genre in parse_json_list(row.get("genres", ""), "genres", str(movie_id)):
                    if "id" in genre and "name" in genre:
                        conn.execute("INSERT OR IGNORE INTO genres (id, name) VALUES (?, ?)", (genre["id"], genre["name"]))
                        conn.execute(
                            "INSERT OR IGNORE INTO movie_genres (movie_id, genre_id) VALUES (?, ?)",
                            (movie_id, genre["id"]),
                        )

                conn.execute(
                    "INSERT INTO ratings (movie_id, vote_average, vote_count) VALUES (?, ?, ?)",
                    (movie_id, to_float(row.get("vote_average")), to_int(row.get("vote_count"))),
                )

                for name, character, order in top_cast(credit["cast"], cast_limit):
                    conn.execute(
                        "INSERT OR IGNORE INTO movie_cast (movie_id, actor_name, character, cast_order) VALUES (?, ?, ?, ?)",
                        (movie_id, name, character, order),
                    )
                    counts["cast"] += 1

                counts["movies"] += 1

        counts["genres"] = conn.execute("SELECT COUNT(*) FROM genres").fetchone()[0]

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the TMDB 5000 dataset into SQLite.")
    parser.add_argument("--movies", type=Path, default=Path("data/tmdb_5000_movies.csv"))
    parser.add_argument("--credits", type=Path, default=Path("data/tmdb_5000_credits.csv"))
    parser.add_argument("--db", default=None, help="Database path (defaults to DB_PATH setting)")
    parser.add_argument("--cast-limit", type=int, default=10, help="Actors stored per movie")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    for path in (args.movies, args.credits):
        if not path.exists():
            parser.error(f"File not found: {path}. Download the TMDB 5000 dataset first (see README).")

    db_path = args.db or get_settings().db_path
    conn = connect(db_path)
    try:
        counts = ingest(args.movies, args.credits, conn, args.cast_limit)
    finally:
        conn.close()

    logger.info(
        "Loaded %d movies (%d skipped), %d genres, %d cast rows into %s",
        counts["movies"], counts["skipped"], counts["genres"], counts["cast"], db_path,
    )


if __name__ == "__main__":
    main()
