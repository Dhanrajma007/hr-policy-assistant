import groq
import httpx
import pytest

from app.agents import SubAgent
from app.citations import Citation
from app.config import DOCUMENTS
from app.llm import FallbackMiddleware, ResilientModel, is_daily_limit
from conftest import ScriptedModel, tool_call

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def rate_limit(daily: bool) -> groq.RateLimitError:
    window = "requests per day (RPD)" if daily else "tokens per minute (TPM)"
    return groq.RateLimitError(
        "limited", response=httpx.Response(429, request=REQUEST, headers={"retry-after": "7"}),
        body={"error": {"message": f"Rate limit reached on {window}"}})


class Failing:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)

    def invoke(self, messages):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_daily_and_minute_limits_are_told_apart():
    assert is_daily_limit(rate_limit(daily=True))
    assert not is_daily_limit(rate_limit(daily=False))


def test_daily_limit_falls_back_immediately_without_waiting():
    waits = []
    model = ResilientModel([Failing(rate_limit(daily=True)), Failing("answer")], sleep=waits.append)
    assert model.invoke([]) == "answer"
    assert waits == []


def test_minute_limit_on_every_model_waits_then_retries():
    waits = []
    model = ResilientModel([Failing(rate_limit(False), "answer"), Failing(rate_limit(False))],
                           sleep=waits.append)
    assert model.invoke([]) == "answer"
    assert waits == [10]


def test_waits_for_a_minute_limited_model_even_if_others_are_out_for_the_day():
    waits = []
    model = ResilientModel([Failing(rate_limit(True), rate_limit(True)),
                            Failing(rate_limit(False), "answer"),
                            Failing(rate_limit(True), rate_limit(True))], sleep=waits.append)
    assert model.invoke([]) == "answer"
    assert waits == [10]


def test_gives_up_when_every_model_is_out_of_daily_quota():
    waits = []
    model = ResilientModel([Failing(rate_limit(True)), Failing(rate_limit(True))], sleep=waits.append)
    with pytest.raises(groq.RateLimitError):
        model.invoke([])
    assert waits == []


def test_agent_switches_to_fallback_model_on_daily_limit(library):
    def exhausted(messages):
        raise rate_limit(daily=True)

    leave = DOCUMENTS["leave"]
    fallback = ScriptedModel(replies=[
        tool_call("search_leave_flexwork", query="leave appendix page two"),
        f"Two weeks [{leave}, p. 2].",
    ])
    agent = SubAgent("leave", ScriptedModel(replies=[exhausted, exhausted]), library,
                     [FallbackMiddleware([fallback], sleep=lambda seconds: None)])

    assert agent.answer("Notice?").citations == [Citation(leave, 2)]
