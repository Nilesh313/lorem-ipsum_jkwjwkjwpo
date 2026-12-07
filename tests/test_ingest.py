from app.db import connect
from scripts.ingest import extract_directors, extract_year, ingest, top_cast
from tests.conftest import write_sample_csvs


def test_extract_year():
    assert extract_year("2010-07-15") == 2010
    assert extract_year("") is None
    assert extract_year(None) is None


def test_extract_directors_dedupes_and_ignores_other_jobs():
    crew = [
        {"name": "Joel Coen", "job": "Director"},
        {"name": "Ethan Coen", "job": "Director"},
        {"name": "Joel Coen", "job": "Director"},
        {"name": "Roger Deakins", "job": "Director of Photography"},
    ]
    assert extract_directors(crew) == "Joel Coen, Ethan Coen"
    assert extract_directors([]) is None


def test_top_cast_respects_billing_order_and_limit():
    cast = [{"name": "B", "order": 1}, {"name": "A", "order": 0}, {"name": "C", "order": 2}]
    assert [name for name, _, _ in top_cast(cast, limit=2)] == ["A", "B"]


def test_ingest_loads_movies_and_skips_bad_rows(sample_db):
    titles = {r["title"] for r in sample_db.execute("SELECT title FROM movies")}
    assert titles == {"Inception", "The Dark Knight", "Toy Story", "Broken Genres"}

    inception = sample_db.execute("SELECT * FROM movies WHERE title = 'Inception'").fetchone()
    assert inception["year"] == 2010
    assert inception["director"] == "Christopher Nolan"

    genres = {r["name"] for r in sample_db.execute(
        "SELECT g.name FROM genres g JOIN movie_genres mg ON mg.genre_id = g.id WHERE mg.movie_id = 27205")}
    assert genres == {"Action", "Science Fiction", "Adventure"}

    rating = sample_db.execute("SELECT vote_average, vote_count FROM ratings WHERE movie_id = 155").fetchone()
    assert (rating["vote_average"], rating["vote_count"]) == (8.2, 12002)

    lead = sample_db.execute("SELECT actor_name FROM movie_cast WHERE movie_id = 862 AND cast_order = 0").fetchone()
    assert lead["actor_name"] == "Tom Hanks"


def test_ingest_is_repeatable(tmp_path):
    movies_path, credits_path = write_sample_csvs(tmp_path)
    conn = connect(str(tmp_path / "repeat.db"))
    first = ingest(movies_path, credits_path, conn)
    second = ingest(movies_path, credits_path, conn)
    assert first == second
    assert conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0] == first["movies"]
    conn.close()
