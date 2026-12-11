"""Smoke-check error handling against a RUNNING server (local, Docker or deployed).

Start the API first (uvicorn app.main:app), then:
    python -m scripts.check_errors
    python -m scripts.check_errors --url http://localhost:8000

Each case sends a bad or tricky request and checks the status code (and sometimes the body).
Exits with code 1 if any case fails, so it can run in CI after a deploy.
"""

import argparse
import sys
from dataclasses import dataclass, field
from typing import Callable

import httpx


@dataclass
class Case:
    name: str
    method: str
    path: str
    expect_status: int
    json: dict | None = None
    params: dict | None = None
    content: str | None = None
    headers: dict = field(default_factory=dict)
    check: Callable[[httpx.Response], bool] | None = None   # extra check on the body
    check_desc: str = ""


def detail_mentions(field_name: str) -> Callable[[httpx.Response], bool]:
    """True if a 422 response names this field as invalid."""
    return lambda r: any(str(e["loc"][-1]) == field_name for e in r.json()["detail"])


CASES = [
    # --- POST /chat: invalid body -> 422 ---
    Case("chat: missing message", "POST", "/chat", 422, json={}, check=detail_mentions("message")),
    Case("chat: empty message", "POST", "/chat", 422, json={"message": ""}, check=detail_mentions("message")),
    Case("chat: 501 characters", "POST", "/chat", 422, json={"message": "x" * 501}, check=detail_mentions("message")),
    Case("chat: message is null", "POST", "/chat", 422, json={"message": None}),
    Case("chat: message is a list", "POST", "/chat", 422, json={"message": ["hi"]}),
    Case("chat: session_id too long", "POST", "/chat", 422, json={"message": "hi", "session_id": "s" * 101},
         check=detail_mentions("session_id")),
    Case("chat: malformed JSON", "POST", "/chat", 422, content='{"message": "hi"',
         headers={"Content-Type": "application/json"}),
    Case("chat: plain-text body", "POST", "/chat", 422, content="message=hi", headers={"Content-Type": "text/plain"}),

    # --- POST /chat: odd but valid input -> 200 with a helpful reply ---
    Case("chat: exactly 500 characters", "POST", "/chat", 200, json={"message": "x" * 500}),
    Case("chat: only spaces", "POST", "/chat", 200, json={"message": "   "},
         check=lambda r: bool(r.json()["answer"]) and r.json()["movies"] == [], check_desc="answer, no movies"),
    Case("chat: gibberish", "POST", "/chat", 200, json={"message": "asdfghjkl qwerty"},
         check=lambda r: r.json()["query"]["intent"] == "unknown", check_desc="intent unknown"),
    Case("chat: off topic", "POST", "/chat", 200, json={"message": "what's the weather today?"},
         check=lambda r: r.json()["movies"] == [], check_desc="no movies"),
    Case("chat: SQL injection text", "POST", "/chat", 200, json={"message": "Tell me about '; DROP TABLE movies; --"}),
    Case("chat: HTML/script text", "POST", "/chat", 200, json={"message": "<script>alert(1)</script>"}),
    Case("chat: unknown session id", "POST", "/chat", 200, json={"message": "who directed it?", "session_id": "never-seen"}),
    Case("chat: unknown extra field", "POST", "/chat", 200, json={"message": "hello", "debug": True}),

    # --- GET /movies: invalid params -> 422 ---
    Case("movies: rating 11", "GET", "/movies", 422, params={"min_rating": 11}, check=detail_mentions("min_rating")),
    Case("movies: rating -1", "GET", "/movies", 422, params={"min_rating": -1}),
    Case("movies: rating not a number", "GET", "/movies", 422, params={"min_rating": "high"}),
    Case("movies: year 1800", "GET", "/movies", 422, params={"year_from": 1800}, check=detail_mentions("year_from")),
    Case("movies: limit 0", "GET", "/movies", 422, params={"limit": 0}, check=detail_mentions("limit")),
    Case("movies: limit 21", "GET", "/movies", 422, params={"limit": 21}),

    # --- GET /movies: valid but no match -> 200 and [] ---
    Case("movies: reversed years", "GET", "/movies", 200, params={"year_from": 2015, "year_to": 2000},
         check=lambda r: r.json() == [], check_desc="empty list"),
    Case("movies: unknown genre", "GET", "/movies", 200, params={"genre": "NotAGenre"},
         check=lambda r: r.json() == [], check_desc="empty list"),
    Case("movies: injection in q", "GET", "/movies", 200, params={"q": "' OR 1=1 --"},
         check=lambda r: r.json() == [], check_desc="empty list"),

    # --- GET /movies/{id} ---
    Case("movie: id not a number", "GET", "/movies/abc", 422),
    Case("movie: unknown id", "GET", "/movies/999999", 404,
         check=lambda r: r.json() == {"detail": "Movie 999999 not found"}, check_desc="clear message"),

    # --- routing ---
    Case("unknown route", "GET", "/does-not-exist", 404),
    Case("GET on /chat", "GET", "/chat", 405),
    Case("POST on /health", "POST", "/health", 405),

    # --- tracing ---
    Case("error keeps request id", "POST", "/chat", 422, json={}, headers={"X-Request-ID": "trace-me-123"},
         check=lambda r: r.headers.get("X-Request-ID") == "trace-me-123", check_desc="X-Request-ID echoed"),
]


def run_case(client: httpx.Client, case: Case) -> tuple[bool, str]:
    try:
        response = client.request(case.method, case.path, json=case.json, params=case.params,
                                  content=case.content, headers=case.headers)
    except httpx.HTTPError as err:
        return False, f"request failed: {err}"
    if response.status_code != case.expect_status:
        return False, f"got {response.status_code}, expected {case.expect_status}: {response.text[:120]}"
    if case.check:
        try:
            if not case.check(response):
                return False, f"status ok, but body check failed ({case.check_desc or 'custom check'})"
        except Exception as err:  # a body that isn't the expected shape is a failure, not a crash
            return False, f"body check error: {err}"
    return True, str(response.status_code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=150) as client:
        try:
            health = client.get("/health").json()
        except httpx.HTTPError:
            sys.exit(f"Cannot reach {args.url}. Start the server first: uvicorn app.main:app")
        print(f"Server: {args.url}  status={health['status']}  movies={health['movies_loaded']}  "
              f"llm={health['llm_provider']}\n")

        failures = 0
        for case in CASES:
            ok, info = run_case(client, case)
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {case.method:<6} {case.path:<16} {case.name:<30} {info}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
