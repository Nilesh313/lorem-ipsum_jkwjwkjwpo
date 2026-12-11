from app.repository import MovieRepository, SearchFilters


def titles(rows):
    return [r["title"] for r in rows]


def test_match_title_exact_fuzzy_and_none(repo):
    assert repo.match_title("inception") == (27205, "Inception")
    assert repo.match_title("The Dark Night")[1] == "The Dark Knight"
    assert repo.match_title("completely unrelated words") is None
    assert repo.match_title("it") is None  # too short for fuzzy matching


def test_match_person(repo):
    assert repo.match_person("christopher nolan", "director") == "Christopher Nolan"
    assert repo.match_person("tom hanx", "actor") == "Tom Hanks"
    assert repo.match_person("tom hanks", "director") is None


def test_search_ranks_by_weighted_rating(repo):
    assert titles(repo.search(SearchFilters(limit=3))) == ["The Dark Knight", "Inception", "Toy Story"]


def test_search_filters(repo):
    assert titles(repo.search(SearchFilters(genres=["Action", "Crime"]))) == ["The Dark Knight"]
    assert titles(repo.search(SearchFilters(year_from=2009, year_to=2011))) == ["Inception"]
    assert titles(repo.search(SearchFilters(min_rating=8.15))) == ["The Dark Knight"]
    assert titles(repo.search(SearchFilters(actor="tom hanks", min_votes=0))) == ["Toy Story"]
    assert set(titles(repo.search(SearchFilters(director="Christopher Nolan")))) == {"Inception", "The Dark Knight"}
    assert repo.search(SearchFilters(year_from=2020)) == []


def test_search_results_include_genres_and_cast(repo):
    row = repo.search(SearchFilters(genres=["Animation"]))[0]
    assert row["genres"] == ["Animation", "Comedy", "Family"]
    assert row["top_cast"] == ["Tom Hanks", "Tim Allen"]


def test_similar_to_excludes_the_movie_itself(repo):
    results = titles(repo.similar_to(27205))
    assert "Inception" not in results and results[0] == "The Dark Knight"


def test_get_movie_details(repo):
    movie = repo.get_movie(862)
    assert movie["title"] == "Toy Story" and movie["director"] == "John Lasseter"
    assert movie["cast"][0] == {"name": "Tom Hanks", "character": "Woody"}
    assert repo.get_movie(999999) is None


def test_sql_injection_is_treated_as_text(repo):
    assert repo.search_titles("'; DROP TABLE movies; --") == []
    assert repo.movie_count() == 4


def test_missing_database_does_not_crash(tmp_path):
    empty = MovieRepository(str(tmp_path / "missing.db"))
    assert empty.movie_count() == 0 and empty.match_title("Inception") is None


def test_count_credits(repo):
    assert repo.count_credits("Christopher Nolan", "director") == 2
    assert repo.count_credits("Tom Hanks", "actor") == 1
    assert repo.count_credits("Tom Hanks", "director") == 0
