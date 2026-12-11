from app.agent import MovieAgent
from app.intent import QueryParser
from tests.conftest import FakeLLM


def make_agent(repo, llm=None):
    return MovieAgent(repo, QueryParser(repo, llm), llm)


def test_llm_answer_is_grounded_in_retrieved_data(repo):
    llm = FakeLLM(reply="Inception (2010) was directed by Christopher Nolan.")
    response = make_agent(repo, llm).chat("Who directed Inception?")

    assert response.answer == "Inception (2010) was directed by Christopher Nolan."
    assert response.llm.provider == "fake" and not response.llm.used_fallback
    assert [m.title for m in response.movies] == ["Inception"]
    # The prompt sent to the LLM contains the database facts and the grounding rules.
    system, user, _ = llm.calls[-1]
    assert "ONLY using the movie data" in system
    assert "Christopher Nolan" in user and "Leonardo DiCaprio" in user


def test_template_answer_when_no_llm_configured(repo):
    response = make_agent(repo).chat("recommend action movies")
    assert response.llm.provider == "none"
    assert response.answer.startswith("Here are some action movies")
    assert "The Dark Knight (2008)" in response.answer


def test_llm_outage_falls_back_to_template(repo):
    response = make_agent(repo, FakeLLM(fail=True)).chat("tell me about toy story")
    assert response.llm.used_fallback is True
    assert "Toy Story (1995)" in response.answer and "John Lasseter" in response.answer


def test_no_results_skips_the_llm(repo):
    llm = FakeLLM()
    response = make_agent(repo, llm).chat("comedy movies directed by christopher nolan")
    assert response.movies == [] and llm.calls == []
    assert "couldn't find" in response.answer


def test_follow_up_in_same_session(repo):
    agent = make_agent(repo)
    first = agent.chat("tell me about toy story")
    second = agent.chat("who directed it?", session_id=first.session_id)
    assert second.query.follow_up is True
    assert second.answer == "Toy Story (1995) was directed by John Lasseter."


def test_follow_up_needs_the_same_session(repo):
    agent = make_agent(repo)
    agent.chat("tell me about toy story", session_id="a")
    assert agent.chat("who directed it?", session_id="b").query.intent == "unknown"


def test_metrics_are_recorded(repo):
    agent = make_agent(repo, FakeLLM())
    agent.chat("hello")
    agent.chat("tell me about inception")
    snapshot = agent.metrics.snapshot()
    assert snapshot["requests"] == 2 and snapshot["llm_calls"] == 1
    assert snapshot["tokens"] == {"prompt": 100, "completion": 20}


def test_years_beyond_the_dataset_show_the_latest_matches(repo):
    # The sample data ends in 2010, like TMDB 5000 ends around 2016.
    response = make_agent(repo).chat("recommend action movies from 2020")
    assert response.movies and response.query.adjusted
    assert "only includes films up to 2010" in response.answer
    assert all(m.year >= 2008 for m in response.movies)


def test_adjustment_is_passed_to_the_llm(repo):
    llm = FakeLLM()
    make_agent(repo, llm).chat("recommend action movies from 2020")
    assert "only includes films up to 2010" in llm.calls[-1][1]
