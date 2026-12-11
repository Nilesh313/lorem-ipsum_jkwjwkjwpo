import json

import pytest

from app.intent import Aspect, Intent, QueryParser
from tests.conftest import FakeLLM


@pytest.fixture
def parser(repo):
    return QueryParser(repo)


@pytest.mark.parametrize("message, title, aspect", [
    ("Tell me about Inception", "Inception", Aspect.GENERAL),
    ("who directed the dark knight?", "The Dark Knight", Aspect.DIRECTOR),
    ("What is Toy Story about", "Toy Story", Aspect.PLOT),
    ("who stars in toy story", "Toy Story", Aspect.CAST),
    ("is inception good?", "Inception", Aspect.RATING),
    ("tell me about the dark night", "The Dark Knight", Aspect.GENERAL),   # typo
    ("Inception", "Inception", Aspect.GENERAL),                            # bare title
])
def test_movie_info(parser, message, title, aspect):
    q = parser.parse(message)
    assert q.intent == Intent.MOVIE_INFO
    assert q.movie_title == title
    assert q.aspect == aspect


@pytest.mark.parametrize("message, expected", [
    ("recommend action movies from 2010", {"genres": ["Action"], "year_from": 2010, "year_to": 2010}),
    ("suggest some sci-fi films from the 2010s", {"genres": ["Science Fiction"], "year_from": 2010, "year_to": 2019}),
    ("comedies from the 90s", {"genres": ["Comedy"], "year_from": 1990, "year_to": 1999}),
    ("crime dramas after 2005", {"genres": ["Drama", "Crime"], "year_from": 2006}),
    ("animated movies before 2000", {"genres": ["Animation"], "year_to": 1999}),
    ("action films rated above 8", {"genres": ["Action"], "min_rating": 8.0}),
    ("movies between 2000 and 1995", {"year_from": 1995, "year_to": 2000}),
    ("christopher nolan movies", {"director": "Christopher Nolan"}),
    ("films directed by christopher nolan", {"director": "Christopher Nolan"}),
    ("movies starring tom hanx", {"actor": "Tom Hanks"}),                    # typo in name
    ("recommend a movie", {}),
])
def test_recommend_filters(parser, message, expected):
    q = parser.parse(message)
    assert q.intent == Intent.RECOMMEND
    for key, value in expected.items():
        actual = getattr(q, key)
        assert (sorted(actual) == sorted(value)) if isinstance(value, list) else actual == value, key


def test_limit_is_parsed_and_capped(parser):
    assert parser.parse("top 3 action movies").limit == 3
    assert parser.parse("top 50 action movies").limit == 20


def test_similar(parser):
    q = parser.parse("movies like Inception")
    assert q.intent == Intent.SIMILAR and q.movie_title == "Inception"


def test_follow_up_uses_previous_movie(parser):
    q = parser.parse("who directed it?", last_movie_id=27205)
    assert q.intent == Intent.MOVIE_INFO and q.movie_id == 27205 and q.follow_up
    assert q.aspect == Aspect.DIRECTOR


def test_greeting_and_unknown(parser):
    assert parser.parse("hello").intent == Intent.GREETING
    assert parser.parse("what's the weather in Galway").intent == Intent.UNKNOWN


def test_search_phrasing_is_not_mistaken_for_a_title(parser):
    q = parser.parse("what is a good comedy from 1995")
    assert q.intent == Intent.RECOMMEND and q.genres == ["Comedy"]


def test_llm_fallback_is_used_only_when_rules_fail(repo):
    llm = FakeLLM(reply=json.dumps({"intent": "recommend", "genres": ["Animation"], "year_from": 1990}))
    parser = QueryParser(repo, llm)

    assert parser.parse("recommend action movies").parser == "rules"
    assert llm.calls == []

    q = parser.parse("I'm in the mood for something nostalgic tonight")
    assert q.parser == "llm" and q.intent == Intent.RECOMMEND
    assert q.genres == ["Animation"] and q.year_from == 1990
    assert llm.calls[0][2] is True  # JSON mode requested


def test_llm_fallback_ignores_invalid_json(repo):
    parser = QueryParser(repo, FakeLLM(reply="not json at all"))
    assert parser.parse("blah blah").intent == Intent.UNKNOWN


def test_llm_values_are_validated_against_the_database(repo):
    llm = FakeLLM(reply=json.dumps({"intent": "recommend", "genres": ["Not A Genre", "Comedy"],
                                    "director": "Nobody Atall"}))
    q = QueryParser(repo, llm).parse("zzz qqq")
    assert q.genres == ["Comedy"] and q.director is None


class BothRolesRepo:
    """A stand-in repository where one person is both an actor and a director."""
    genres = ["Action", "Comedy"]

    def __init__(self, acting: int, directing: int):
        self.credits = {"actor": acting, "director": directing}

    def match_title(self, *args, **kwargs):
        return None

    def find_title_in_text(self, *args, **kwargs):
        return None

    def match_person(self, name, role, min_score=80):
        return "Tom Hanks" if "hanks" in name else None

    def count_credits(self, name, role):
        return self.credits[role]


def test_name_matching_both_roles_uses_the_main_role():
    # Tom Hanks acted in far more films than he directed -> treat as actor.
    q = QueryParser(BothRolesRepo(acting=20, directing=2)).parse("Tom Hanks movies")
    assert q.actor == "Tom Hanks" and q.director is None
    # The reverse case -> treat as director.
    q = QueryParser(BothRolesRepo(acting=1, directing=9)).parse("Tom Hanks movies")
    assert q.director == "Tom Hanks" and q.actor is None


class StarWarsRepo:
    """A stand-in repository with a title that contains a genre word ("Star Wars" / War)."""
    genres = ["War", "Action"]

    def match_title(self, candidate, min_score=88):
        return (11, "Star Wars") if candidate.strip() == "star wars" else None

    def find_title_in_text(self, text, multi_word_only=False):
        return (11, "Star Wars") if "star wars" in text else None

    def match_person(self, *args, **kwargs):
        return None

    def count_credits(self, *args):
        return 0


@pytest.mark.parametrize("message", [
    "Which actor worked in Star Wars",
    "which actors were in star wars?",
    "who was in Star Wars",
    "star wars cast",
])
def test_cast_questions_find_the_title(message):
    q = QueryParser(StarWarsRepo()).parse(message)
    assert q.intent == Intent.MOVIE_INFO and q.movie_title == "Star Wars"
    assert q.aspect == Aspect.CAST


def test_words_inside_a_title_are_not_read_as_genres():
    assert QueryParser(StarWarsRepo()).parse("recommend war movies").genres == ["War"]
    assert QueryParser(StarWarsRepo()).parse("movies like star wars").intent == Intent.SIMILAR


def test_find_title_in_text(repo):
    assert repo.find_title_in_text("which actor worked in the dark knight?") == (155, "The Dark Knight")
    assert repo.find_title_in_text("recommend something fun") is None


def test_llm_fallback_accepts_null_lists(repo):
    # llama3.2:3b replied {"genres": null, ...}: it should mean "no genres", not a failed parse.
    reply = json.dumps({"intent": "recommend", "genres": None, "year_from": 1995, "year_to": 1995,
                        "min_rating": None, "actor": None, "director": None, "title": None})
    q = QueryParser(repo, FakeLLM(reply=reply)).parse("something nice to watch, ideally from ninety five")
    assert q.intent.value == "recommend" and q.parser == "llm"
    assert q.genres == [] and q.year_from == 1995


@pytest.mark.parametrize("message", ["   ", "?!?!", "🎬🍿", "a b"])
def test_llm_is_not_called_for_messages_without_words(repo, message):
    llm = FakeLLM(reply="{}")
    assert QueryParser(repo, llm).parse(message).intent.value == "unknown"
    assert llm.calls == []
