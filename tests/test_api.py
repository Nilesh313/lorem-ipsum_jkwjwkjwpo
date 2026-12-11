import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


@pytest.fixture
def client(sample_db_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", sample_db_path)
    monkeypatch.setenv("LLM_PROVIDER", "none")
    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "movies_loaded": 4, "llm_provider": "none"}


def test_chat_returns_answer_interpretation_and_data(client):
    response = client.post("/chat", json={"message": "Recommend action movies from 2008"})
    assert response.status_code == 200
    body = response.json()
    assert body["query"]["intent"] == "recommend"
    assert body["query"]["genres"] == ["Action"]
    assert [m["title"] for m in body["movies"]] == ["The Dark Knight"]
    assert "The Dark Knight" in body["answer"]
    assert body["session_id"] and response.headers["X-Request-ID"]


def test_chat_follow_up_with_session(client):
    first = client.post("/chat", json={"message": "Tell me about Inception"}).json()
    second = client.post("/chat", json={"message": "who directed it?", "session_id": first["session_id"]}).json()
    assert "Christopher Nolan" in second["answer"]


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "x" * 501}])
def test_chat_validates_input(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_movies_search_by_filters_and_title(client):
    by_filter = client.get("/movies", params={"genre": ["Action", "Crime"]}).json()
    assert [m["title"] for m in by_filter] == ["The Dark Knight"]
    by_title = client.get("/movies", params={"q": "toy"}).json()
    assert by_title[0]["title"] == "Toy Story"
    assert client.get("/movies", params={"min_rating": 11}).status_code == 422


def test_movie_detail_and_404(client):
    detail = client.get("/movies/862").json()
    assert detail["title"] == "Toy Story" and detail["cast"][0]["name"] == "Tom Hanks"
    assert client.get("/movies/999999").status_code == 404


def test_genres_and_metrics(client):
    assert "Animation" in client.get("/genres").json()
    client.post("/chat", json={"message": "hello"})
    assert client.get("/metrics").json()["requests"] >= 1


def test_empty_database_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "empty.db"))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    get_settings.cache_clear()
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/chat", json={"message": "hello"}).status_code == 503
    get_settings.cache_clear()


def test_root_serves_the_chat_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Front Row" in response.text
