"""Checks that the evaluation harness itself scores correctly (on the small sample data)."""

from app.agent import MovieAgent
from app.intent import QueryParser
from eval.run_eval import run, summarise
from tests.conftest import FakeLLM

CASES = [
    {"id": "info", "turns": ["Who directed Inception?"],
     "expect": {"intent": "movie_info", "title": "Inception", "aspect": "director", "answer_contains": ["Nolan"]}},
    {"id": "rec", "turns": ["action movies from 2008"],
     "expect": {"intent": "recommend", "genres": ["Action"], "year_from": 2008, "results_satisfy_filters": True}},
    {"id": "wrong-expectation", "turns": ["hello"], "expect": {"intent": "recommend"}},
]


def test_eval_scores_cases(repo):
    agent = MovieAgent(repo, QueryParser(repo), None)
    rows = run(CASES, agent, repo.all_titles())
    assert [r["passed"] for r in rows] == [True, True, False]
    summary = summarise(rows)
    assert summary["intent_accuracy"] == round(2 / 3, 3)
    assert summary["entity_accuracy"] == 1.0


def test_grounding_check_flags_titles_that_were_not_retrieved(repo):
    llm = FakeLLM(reply="Inception was directed by Christopher Nolan, who also made The Dark Knight.")
    agent = MovieAgent(repo, QueryParser(repo), llm)
    row = run(CASES[:1], agent, repo.all_titles())[0]
    assert row["checks"]["grounded"] is False
    assert row["ungrounded_titles"] == ["The Dark Knight"]

