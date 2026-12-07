"""Evaluate the agent end to end on a labelled set of conversations.

Usage:
    python -m eval.run_eval                       # uses DB_PATH and LLM_PROVIDER from .env
    python -m eval.run_eval --provider none       # parsing + retrieval only, no LLM cost
    python -m eval.run_eval --provider openai --out eval/results_openai.json

Scores, per case and overall:
  - intent accuracy        : was the message classified correctly?
  - entity accuracy        : were title, genres, years, people, rating extracted correctly?
  - retrieval              : do results satisfy the filters / include or exclude expected titles?
  - answer checks          : required facts present; no movie titles mentioned that weren't retrieved
  - latency, LLM fallbacks and token usage
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from app.agent import MovieAgent, SessionStore
from app.config import get_settings
from app.intent import QueryParser
from app.llm import build_llm
from app.repository import MovieRepository

ENTITY_KEYS = ["title", "aspect", "genres", "year_from", "year_to", "min_rating", "actor", "director"]


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_entities(expect: dict, query: dict) -> dict[str, bool]:
    results = {}
    for key in ENTITY_KEYS:
        if key not in expect:
            continue
        actual = query["movie_title"] if key == "title" else query.get(key)
        wanted = expect[key]
        results[key] = sorted(actual or []) == sorted(wanted) if isinstance(wanted, list) else actual == wanted
    return results


def check_retrieval(expect: dict, query: dict, movies: list[dict]) -> dict[str, bool]:
    titles = [m["title"] for m in movies]
    results = {}
    if "result_count" in expect:
        results["result_count"] = len(movies) == expect["result_count"]
    if "results_include" in expect:
        results["results_include"] = all(t in titles for t in expect["results_include"])
    if "results_exclude" in expect:
        results["results_exclude"] = not any(t in titles for t in expect["results_exclude"])
    if expect.get("results_satisfy_filters"):
        results["results_satisfy_filters"] = bool(movies) and all(_satisfies(m, query) for m in movies)
    return results


def _satisfies(movie: dict, q: dict) -> bool:
    year, rating = movie.get("year"), movie.get("rating")
    return (
        set(q.get("genres") or []) <= set(movie.get("genres") or [])
        and (q.get("year_from") is None or (year is not None and year >= q["year_from"]))
        and (q.get("year_to") is None or (year is not None and year <= q["year_to"]))
        and (q.get("min_rating") is None or (rating is not None and rating >= q["min_rating"]))
    )


def check_answer(expect: dict, answer: str, movies: list[dict], known_titles: set[str]) -> dict[str, bool]:
    results = {}
    if "answer_contains" in expect:
        results["answer_contains"] = all(s.lower() in answer.lower() for s in expect["answer_contains"])
    if movies:
        # Grounding heuristic: the answer should not name movies that weren't retrieved.
        retrieved = {m["title"] for m in movies}
        mentioned = {t for t in known_titles
                     if len(t) >= 6 and t not in retrieved and re.search(rf"\b{re.escape(t)}\b", answer)}
        # Ignore titles that are substrings of a retrieved title ("Toy Story" inside "Toy Story 2").
        mentioned = {t for t in mentioned if not any(t in r for r in retrieved)}
        results["grounded"] = not mentioned
        if mentioned:
            results["_ungrounded_titles"] = sorted(mentioned)  # type: ignore[assignment]
    return results


def run(cases: list[dict], agent: MovieAgent, known_titles: set[str]) -> list[dict]:
    rows = []
    for case in cases:
        session_id = f"eval-{case['id']}"
        start = time.perf_counter()
        for message in case["turns"]:
            response = agent.chat(message, session_id).model_dump()
        latency_ms = int((time.perf_counter() - start) * 1000)

        expect, query, movies = case["expect"], response["query"], response["movies"]
        checks = {"intent": query["intent"] == expect["intent"]}
        checks.update(check_entities(expect, query))
        checks.update(check_retrieval(expect, query, movies))
        checks.update(check_answer(expect, response["answer"], movies, known_titles))
        ungrounded = checks.pop("_ungrounded_titles", None)

        rows.append({
            "id": case["id"], "turns": case["turns"], "passed": all(checks.values()), "checks": checks,
            "ungrounded_titles": ungrounded, "answer": response["answer"],
            "returned": [m["title"] for m in movies], "query": query, "llm": response["llm"],
            "latency_ms": latency_ms,
        })
    return rows


def summarise(rows: list[dict]) -> dict:
    def rate(name: str) -> float | None:
        values = [r["checks"][name] for r in rows if name in r["checks"]]
        return round(sum(values) / len(values), 3) if values else None

    entity_values = [v for r in rows for k, v in r["checks"].items() if k in ENTITY_KEYS]
    retrieval_values = [v for r in rows for k, v in r["checks"].items() if k.startswith("result")]
    latencies = sorted(r["latency_ms"] for r in rows)
    llm_rows = [r for r in rows if r["llm"]["provider"] != "none" or r["llm"]["used_fallback"]]
    return {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "intent_accuracy": rate("intent"),
        "entity_accuracy": round(sum(entity_values) / len(entity_values), 3) if entity_values else None,
        "retrieval_accuracy": round(sum(retrieval_values) / len(retrieval_values), 3) if retrieval_values else None,
        "answer_contains_rate": rate("answer_contains"),
        "grounded_rate": rate("grounded"),
        "llm_calls": len(llm_rows),
        "llm_fallbacks": sum(r["llm"]["used_fallback"] for r in rows),
        "prompt_tokens": sum(r["llm"]["prompt_tokens"] or 0 for r in rows),
        "completion_tokens": sum(r["llm"]["completion_tokens"] or 0 for r in rows),
        "latency_ms_p50": statistics.median(latencies) if latencies else None,
        "latency_ms_max": latencies[-1] if latencies else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=Path("eval/cases.jsonl"))
    parser.add_argument("--provider", choices=["openai", "ollama", "none"], default=None)
    parser.add_argument("--db", default=None)
    parser.add_argument("--out", type=Path, default=Path("eval/results.json"))
    args = parser.parse_args()

    settings = get_settings()
    if args.provider:
        settings.llm_provider = args.provider
    db_path = args.db or settings.db_path

    repo = MovieRepository(db_path)
    if repo.movie_count() == 0:
        raise SystemExit(f"No movies in {db_path}. Run the ingestion script first.")
    llm = build_llm(settings)
    agent = MovieAgent(repo, QueryParser(repo, llm), llm, SessionStore())
    known_titles = repo.all_titles()

    rows = run(load_cases(args.cases), agent, known_titles)
    summary = summarise(rows)

    for r in rows:
        failed = [k for k, v in r["checks"].items() if not v]
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']:<22} {r['latency_ms']:>6}ms  {', '.join(failed)}")
    print("\nSummary (provider=%s):" % (llm.provider if llm else "none"))
    for key, value in summary.items():
        print(f"  {key:<22} {value}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2), encoding="utf-8")
    print(f"\nDetailed results written to {args.out}")


if __name__ == "__main__":
    main()
