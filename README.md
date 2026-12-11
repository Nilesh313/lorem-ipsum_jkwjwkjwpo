# Movie Virtual Agent API

A REST API for a conversational virtual agent that answers questions about movies. It combines **structured retrieval** from a local SQLite database (TMDB 5000 dataset) with **LLM-generated answers** (OpenAI or a local model via Ollama).

```
POST /chat  {"message": "Recommend sci-fi movies from the 90s"}
      │
      ▼
 1. Understand   QueryParser: rules + fuzzy matching against real DB values
                 (LLM extraction only as a fallback, validated before use)
      │          → intent + filters, e.g. recommend / genres=[Science Fiction] / 1990–1999
      ▼
 2. Retrieve     MovieRepository: parameterised SQL, ranked by weighted rating
      │          → the movies (and facts) the answer may use
      ▼
 3. Answer       LLM phrases a reply using ONLY the retrieved data
                 (template answer if no LLM is configured or the LLM fails)
      ▼
 Response: answer + how the query was interpreted + the structured movies + LLM usage
```

## Approach: combining structured data with an LLM

The core design choice is that **the database decides what is true, and the LLM decides how to say it**.

- **Understanding the question** uses deterministic rules first (regex for years, ratings and limits; a genre vocabulary with synonyms like "sci-fi" and "romcom"), and **fuzzy matching against values that actually exist in the database** (titles, actors, directors), so typos like "the dark night" or "tom hanx" still work. Only if the rules can't classify a message is the LLM asked to extract the same filters as JSON. That output is validated with Pydantic and matched against the database just like the rules' output. **The LLM never writes SQL.**
- **Retrieval** is plain parameterised SQL (safe from injection). Results are ranked by a **weighted rating** (the IMDb-style formula) so a 9.0 from 5 votes doesn't outrank an 8.3 from 10,000.
- **Answer generation**: only the retrieved records are sent to the LLM as compact JSON, with instructions to use nothing else. If nothing was found, the LLM is **not called** (there is nothing to ground an answer on), which avoids invented answers and saves cost.
- **Resilience**: the LLM provider is switchable (`openai`, `ollama`, or `none`). If the LLM times out or fails, the agent falls back to a deterministic template answer built from the same data, and reports `used_fallback: true`.
- **Transparency**: every response includes how the message was interpreted and the structured movies used, so clients can render cards and reviewers can see why an answer was given.
- **Follow-ups**: pass back the `session_id` to ask "who directed it?" about the previous movie.

## Setup

Requirements: Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then choose the LLM provider (see below)
```

### 1. Get the data

Download the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle and put both files in `data/`:

```
data/tmdb_5000_movies.csv
data/tmdb_5000_credits.csv
```

### 2. Load it into SQLite

```bash
python -m scripts.ingest
# INFO ingest: Loaded 4803 movies (0 skipped), 20 genres, ... cast rows into data/movies.db
```

Re-running replaces the data. Tables: `movies` (title, year, overview, director, runtime), `genres` + `movie_genres`, `ratings` (TMDB vote average and count), `movie_cast` (top 10 billed actors).

### 3. Choose an LLM (in `.env`)

| `LLM_PROVIDER` | What you need |
| --- | --- |
| `ollama` (default) | [Install Ollama](https://ollama.com), then `ollama pull llama3.2:3b` (or set `OLLAMA_MODEL`) |
| `openai` | `OPENAI_API_KEY=...` (model set by `OPENAI_MODEL`, default `gpt-4o-mini`) |
| `none` | Nothing: answers use templates. Handy for testing without a model |

Ollama exposes an OpenAI-compatible API, so the same client code serves both providers.

### 4. Run

```bash
uvicorn app.main:app --reload
```

- **Chat page:** http://localhost:8000/ : a simple web interface for talking to the agent. Each reply shows the movies as tickets, and a side panel shows how the question was understood (intent, filters, parser, model, tokens). Click a ticket for full details.
- **Interactive API docs:** http://localhost:8000/docs

### Docker (optional)

```bash
docker compose up -d                                   # API + Ollama
docker compose exec ollama ollama pull llama3.2:3b
docker compose run --rm api python -m scripts.ingest   # with the CSVs in ./data
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/chat` | Talk to the agent (answer + interpretation + data) |
| `GET` | `/movies` | Structured search without the LLM: `q` (title), `genre` (repeatable), `year_from`, `year_to`, `min_rating`, `actor`, `director`, `limit` |
| `GET` | `/movies/{id}` | Full details for one movie, including cast |
| `GET` | `/genres` | Available genres |
| `GET` | `/` | The chat web page (`app/static/index.html`), which calls this same API |
| `GET` | `/health` | Data loaded? Which LLM provider? (`degraded` if the DB is empty) |
| `GET` | `/metrics` | Requests by intent, LLM calls and fallbacks, tokens, latency p50/p95 |

Every response carries an `X-Request-ID` header, which also appears in the logs.

### Example: a question about one movie

Illustrative output with Ollama. Exact wording, latency and token counts will vary.

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Who directed The Dark Knight?", "session_id": "demo"}'
```

```json
{
  "session_id": "demo",
  "answer": "The Dark Knight (2008) was directed by Christopher Nolan.",
  "query": {"intent": "movie_info", "aspect": "director", "movie_title": "The Dark Knight",
            "genres": [], "year_from": null, "year_to": null, "min_rating": null,
            "actor": null, "director": null, "parser": "rules", "confidence": 0.9, "follow_up": false},
  "movies": [{"id": 155, "title": "The Dark Knight", "year": 2008, "genres": ["Action", "Crime", "Drama"],
              "director": "Christopher Nolan", "rating": 8.2, "vote_count": 12002,
              "top_cast": ["Christian Bale", "Heath Ledger", "Aaron Eckhart"], "overview": "..."}],
  "llm": {"provider": "ollama", "model": "llama3.2:3b", "used_fallback": false,
          "latency_ms": 1840, "prompt_tokens": 412, "completion_tokens": 31,
          "total_tokens": 443, "estimated_cost_usd": 0.0000804},
  "prompt_version": "2025-12-v1"
}
```

### Example: a follow-up in the same session

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Who stars in it?", "session_id": "demo"}'
```

### Example: recommendations

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Recommend action movies from 2012"}'
```

The response's `query` shows `"intent": "recommend", "genres": ["Action"], "year_from": 2012, "year_to": 2012`, and `movies` lists the ranked results the answer was written from.

### Other things you can ask

- "Tell me about Inception", "What is Toy Story about?", "Is The Godfather good?"
- "Suggest some sci-fi films from the 90s", "Romantic comedies after 2005", "Top 3 crime dramas"
- "Christopher Nolan movies", "Films starring Leonardo DiCaprio from the 2000s"
- "Horror movies rated above 7", "Movies like Toy Story"

## Tests

```bash
pytest
```

130 tests run in seconds on a tiny built-in sample (no dataset or LLM needed). They cover ingestion edge cases, query parsing (including typos and the LLM fallback), SQL retrieval and ranking, SQL-injection safety, the agent (grounded prompts, LLM outage fallback, follow-ups), the API (validation, 404s, 503 when the database is empty) and the evaluation harness. LLMs are replaced by a fake client in tests.

To check error handling against a running server (local, Docker or deployed), run `python -m scripts.check_errors` (31 checks: invalid input, unknown resources, wrong methods, injection attempts).


### Tokens and estimated cost

Every `/chat` response reports the LLM's `prompt_tokens`, `completion_tokens`, `total_tokens` and an
`estimated_cost_usd`. The chat page shows them under each answer, with running totals for the conversation
in the header, and `GET /metrics` adds them up since startup. A local Ollama model costs nothing per call,
so the estimate uses example hosted-model prices (`COST_PER_1M_INPUT_TOKENS=0.15`,
`COST_PER_1M_OUTPUT_TOKENS=0.60` in `.env`) to show what the same traffic would cost on a paid API.
Answers that need no LLM (greetings, no results) use 0 tokens.

## Evaluation

Beyond unit tests, `eval/` holds a labelled set of 25 realistic conversations (`eval/cases.jsonl`) and a harness that scores the agent end to end on the real dataset:

```bash
python -m eval.run_eval --provider none      # parsing + retrieval only (no LLM cost)
python -m eval.run_eval --provider ollama    # adds answer checks with the LLM
```

It reports intent accuracy, entity extraction accuracy, retrieval checks (results satisfy the filters, expected titles included or excluded), answer checks (required facts present, and a grounding check that flags movie titles the answer mentions but weren't retrieved), LLM fallbacks, tokens and latency. Detailed results go to `eval/results.json`.

Results on the full TMDB 5000 dataset (4,803 movies), parsing and retrieval only (`--provider none`):

| Metric | Result |
| --- | --- |
| Cases passed | 25 / 25 |
| Intent accuracy | 100% |
| Entity extraction accuracy | 100% |
| Retrieval checks | 100% |
| Median latency (no LLM) | under 10 ms |

The first run scored 23 / 24: "Tom Hanks movies" was treated as a director search, because Tom Hanks has also directed films in the dataset. The fix was to use the role a person has more credits in when a name matches both, which is now covered by tests.

A second issue was found by trying the agent: "Which actor worked in Star Wars" returned war movies. The answer matched its data, so this was a parsing error rather than an LLM hallucination: the phrasing wasn't recognised, and "Wars" matched the War genre. The parser now finds known titles inside a sentence and removes them before extracting filters, with tests and an evaluation case added.

## Design decisions and trade-offs

- **Rules first, LLM as fallback for parsing**: predictable, fast and free for common phrasings, and easy to test. The LLM handles unusual phrasing, but its output is still validated against the database.
- **TMDB 5000 over MovieLens**: it contains every field the agent needs (overview, cast, director). Ratings are TMDB's vote average and count rather than per-user ratings.
- **Director stored on the movie; cast in its own table**: most films have one director (co-directors are stored comma-separated), while cast is one-to-many and searched by name.
- **A connection per query**: SQLite connections are cheap, and this keeps the repository thread-safe under FastAPI's thread pool without locks.
- **Synchronous endpoints**: the OpenAI client is used synchronously; FastAPI runs these in a thread pool. Async clients would be the next step for higher concurrency.

## What's incomplete, and next steps

This is a proof of concept. Not done, or deliberately simple:

- **Database**: SQLite was chosen because it needs zero setup and fits a single-service proof of concept. All SQL lives in `MovieRepository`, so moving to PostgreSQL for production means changing only that layer: a connection pool, PostgreSQL syntax, Alembic migrations, and pgvector for semantic search.
- **Session memory is in-process** (last movie per session). In production it would live in Redis with an expiry, so it works across instances.
- **Metrics are in-memory JSON** at `/metrics`. In production: Prometheus or OpenTelemetry metrics, tracing per request, and dashboards for latency, cost and fallbacks.
- **No authentication or rate limiting** on the API.
- **Semantic search** over plot overviews (embeddings in a vector index) would answer questions like "movies about time travel", which keyword filters can't.
- **Ratings** are TMDB averages; MovieLens user ratings could be joined via its `links.csv` (MovieLens → TMDB IDs).
- **Streaming responses** (server-sent events) would improve perceived latency for chat and voice clients.
- The dataset covers films up to about 2016. For later years (e.g. "action movies from 2020") the agent shows the most recent matches instead and says so (`query.adjusted` in the response).