"""Error validation: bad input, missing data, unknown resources and failures all return clear,
safe responses with the right status code, and never crash the server or leak internals."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from tests.conftest import FakeLLM


@pytest.fixture
def client(sample_db_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", sample_db_path)
    monkeypatch.setenv("LLM_PROVIDER", "none")
    get_settings.cache_clear()
    # raise_server_exceptions=False lets us see the 500 response the user would get.
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    get_settings.cache_clear()


def error_fields(response) -> set[str]:
    """The field names FastAPI reports as invalid in a 422 response."""
    return {str(e["loc"][-1]) for e in response.json()["detail"]}


# ---------- POST /chat: request body validation (422) ----------

@pytest.mark.parametrize("payload, bad_field", [
    ({}, "message"),                                   # missing
    ({"message": ""}, "message"),                      # empty
    ({"message": "x" * 501}, "message"),               # over 500 characters
    ({"message": None}, "message"),                    # null
    ({"message": ["hello"]}, "message"),               # wrong type: list
    ({"message": {"text": "hi"}}, "message"),          # wrong type: object
    ({"message": "hi", "session_id": "s" * 101}, "session_id"),  # session id too long
    ({"message": "hi", "session_id": 123}, "session_id"),        # wrong type
])
def test_chat_rejects_invalid_body(client, payload, bad_field):
    response = client.post("/chat", json=payload)
    assert response.status_code == 422
    assert bad_field in error_fields(response)


def test_chat_accepts_the_boundary_length(client):
    assert client.post("/chat", json={"message": "x" * 500}).status_code == 200


def test_chat_rejects_malformed_json(client):
    response = client.post("/chat", content='{"message": "hi"', headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_chat_rejects_a_non_json_body(client):
    response = client.post("/chat", content="message=hi", headers={"Content-Type": "text/plain"})
    assert response.status_code == 422


def test_chat_ignores_unknown_fields(client):
    # Extra fields are ignored rather than rejected, so older or newer clients keep working.
    assert client.post("/chat", json={"message": "hello", "debug": True}).status_code == 200


def test_validation_errors_say_what_is_wrong(client):
    detail = client.post("/chat", json={"message": ""}).json()["detail"][0]
    assert detail["loc"] == ["body", "message"]
    assert "at least 1 character" in detail["msg"]


# ---------- POST /chat: valid but unhelpful input (200, never a crash) ----------

@pytest.mark.parametrize("message", [
    "   ",                                  # only spaces
    "?!?!",                                 # only punctuation
    "asdfghjkl qwerty",                     # gibberish
    "what's the weather today?",            # off topic
    "🎬🍿",                                 # emoji only
    "Tell me about a movie that does not exist at all",
])
def test_chat_handles_unhelpful_messages(client, message):
    response = client.post("/chat", json={"message": message})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]                 # always a reply the user can read
    assert body["movies"] == []           # nothing invented


@pytest.mark.parametrize("message", [
    "Tell me about '; DROP TABLE movies; --",
    "action movies from 2008' OR '1'='1",
    "<script>alert(1)</script>",
])
def test_chat_treats_injection_attempts_as_text(client, message, sample_db_path):
    assert client.post("/chat", json={"message": message}).status_code == 200
    conn = sqlite3.connect(sample_db_path)
    assert conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0] == 4   # table still intact
    conn.close()


def test_unknown_session_id_is_not_an_error(client):
    response = client.post("/chat", json={"message": "who directed it?", "session_id": "never-seen"})
    assert response.status_code == 200
    assert response.json()["session_id"] == "never-seen"


# ---------- GET /movies: query parameter validation ----------

@pytest.mark.parametrize("params, bad_field", [
    ({"min_rating": 11}, "min_rating"),
    ({"min_rating": -1}, "min_rating"),
    ({"min_rating": "high"}, "min_rating"),
    ({"year_from": 1800}, "year_from"),
    ({"year_to": 3000}, "year_to"),
    ({"year_from": "twenty"}, "year_from"),
    ({"limit": 0}, "limit"),
    ({"limit": 21}, "limit"),
    ({"limit": "ten"}, "limit"),
])
def test_movies_rejects_invalid_params(client, params, bad_field):
    response = client.get("/movies", params=params)
    assert response.status_code == 422
    assert bad_field in error_fields(response)


@pytest.mark.parametrize("params", [
    {"year_from": 2015, "year_to": 2000},       # reversed range
    {"genre": ["NotAGenre"]},                    # unknown genre
    {"actor": "Nobody Atall"},                   # unknown person
    {"q": "zzzzzz"},                             # no title match
    {"q": "' OR 1=1 --"},                        # injection attempt
])
def test_movies_returns_empty_list_when_nothing_matches(client, params):
    response = client.get("/movies", params=params)
    assert response.status_code == 200
    assert response.json() == []


# ---------- GET /movies/{id} ----------

def test_movie_id_must_be_a_number(client):
    response = client.get("/movies/abc")
    assert response.status_code == 422
    assert "movie_id" in error_fields(response)


@pytest.mark.parametrize("movie_id", [999999, 0, -5])
def test_unknown_movie_returns_404_with_a_message(client, movie_id):
    response = client.get(f"/movies/{movie_id}")
    assert response.status_code == 404
    assert response.json() == {"detail": f"Movie {movie_id} not found"}


# ---------- routing ----------

def test_unknown_route_returns_404(client):
    assert client.get("/does-not-exist").status_code == 404


@pytest.mark.parametrize("method, path", [("GET", "/chat"), ("POST", "/health"), ("DELETE", "/movies/862")])
def test_wrong_method_returns_405(client, method, path):
    assert client.request(method, path).status_code == 405


# ---------- missing data (503) ----------

@pytest.mark.parametrize("method, path", [
    ("POST", "/chat"), ("GET", "/movies"), ("GET", "/movies/862"), ("GET", "/genres"),
])
def test_empty_database_returns_503_everywhere(tmp_path, monkeypatch, method, path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "empty.db"))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    get_settings.cache_clear()
    with TestClient(app) as c:
        response = c.request(method, path, json={"message": "hello"} if method == "POST" else None)
        assert response.status_code == 503
        assert "ingestion script" in response.json()["detail"]
        assert c.get("/health").status_code == 200          # health still answers
    get_settings.cache_clear()


# ---------- failures inside the app ----------

def test_unexpected_error_returns_safe_500(client, monkeypatch):
    def broken_chat(*args, **kwargs):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(app.state.agent, "chat", broken_chat)

    response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "secret" not in response.text and "Traceback" not in response.text


def test_llm_outage_still_returns_200_with_fallback(client, monkeypatch):
    agent = app.state.agent
    monkeypatch.setattr(agent, "llm", FakeLLM(fail=True))

    response = client.post("/chat", json={"message": "Tell me about Inception"})
    assert response.status_code == 200
    body = response.json()
    assert body["llm"]["used_fallback"] is True
    assert "Inception" in body["answer"]                   # answer built from the database


def test_errors_still_carry_a_request_id(client):
    response = client.post("/chat", json={}, headers={"X-Request-ID": "trace-me-123"})
    assert response.status_code == 422
    assert response.headers["X-Request-ID"] == "trace-me-123"
