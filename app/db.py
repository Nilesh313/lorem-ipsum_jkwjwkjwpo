"""SQLite connection helper and database schema."""

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS movies (
    id           INTEGER PRIMARY KEY,          -- TMDB movie id
    title        TEXT    NOT NULL,
    year         INTEGER,
    release_date TEXT,
    overview     TEXT,
    director     TEXT,
    runtime      INTEGER,
    popularity   REAL
);

CREATE TABLE IF NOT EXISTS genres (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS movie_genres (
    movie_id INTEGER NOT NULL REFERENCES movies(id) ON DELETE CASCADE,
    genre_id INTEGER NOT NULL REFERENCES genres(id) ON DELETE CASCADE,
    PRIMARY KEY (movie_id, genre_id)
);

CREATE TABLE IF NOT EXISTS ratings (
    movie_id     INTEGER PRIMARY KEY REFERENCES movies(id) ON DELETE CASCADE,
    vote_average REAL,
    vote_count   INTEGER,
    source       TEXT NOT NULL DEFAULT 'tmdb'
);

CREATE TABLE IF NOT EXISTS movie_cast (
    movie_id   INTEGER NOT NULL REFERENCES movies(id) ON DELETE CASCADE,
    actor_name TEXT    NOT NULL,
    character  TEXT,
    cast_order INTEGER NOT NULL,
    PRIMARY KEY (movie_id, cast_order)
);

CREATE INDEX IF NOT EXISTS idx_movies_title    ON movies (title COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_movies_year     ON movies (year);
CREATE INDEX IF NOT EXISTS idx_movies_director ON movies (director COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_cast_actor      ON movie_cast (actor_name COLLATE NOCASE);
"""


def connect(db_path: str) -> sqlite3.Connection:
    """Open a connection that returns rows as dict-like objects."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
