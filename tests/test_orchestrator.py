import pytest
from pydantic import ValidationError

from app.agents import AgentAnswer
from app.citations import NOT_FOUND, Citation
from app.config import DOCUMENTS
from app.orchestrator import FIXED_REPLIES, REPHRASE, Orchestrator, RouteDecision
from conftest import ScriptedModel

LEAVE = Citation(DOCUMENTS["leave"], 2)
TRAVEL = Citation(DOCUMENTS["travel"], 1)


class FakeRouter:
    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        decision = self.decisions.pop(0)
        if isinstance(decision, Exception):
            raise decision
        return decision


class FakeAgent:
    def __init__(self, domain, answer=None, citations=(), error=None):
        self.domain, self.error, self.questions = domain, error, []
        self.result = AgentAnswer(domain, answer or NOT_FOUND, list(citations), [])

    def answer(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.result


def policy(*domains, question="standalone question"):
    return RouteDecision(request_type="policy", standalone_question=question,
                         tasks=[{"domain": d, "question": f"{d}: {question}"} for d in domains])


def agents(*fakes):
    return {fake.domain: fake for fake in fakes}


@pytest.mark.parametrize("kind", ["greeting", "off_topic", "personal_data", "unindexed_policy"])
def test_non_policy_requests_get_fixed_reply_without_retrieval(kind):
    leave = FakeAgent("leave", "x")
    router = FakeRouter(RouteDecision(request_type=kind, standalone_question="q",
                                      tasks=[{"domain": "leave", "question": "q"}]))

    reply = Orchestrator(router, agents(leave), writer=None).ask("q", [])

    assert (reply.answer, reply.citations, reply.domains) == (FIXED_REPLIES[kind], [], [])
    assert leave.questions == []


def test_invalid_route_is_retried_then_asks_to_rephrase():
    leave = FakeAgent("leave", f"Ten days [{LEAVE.file}, p. 2]", [LEAVE])
    invalid = ValidationError.from_exception_data("RouteDecision", [])

    retried = Orchestrator(FakeRouter(invalid, policy("leave")), agents(leave), None).ask("q", [])
    gave_up = Orchestrator(FakeRouter(None, invalid), agents(leave), None).ask("q", [])

    assert retried.citations == [LEAVE]
    assert gave_up.answer == REPHRASE


def test_follow_up_uses_history_and_standalone_question():
    leave = FakeAgent("leave", f"Yes [{LEAVE.file}, p. 2]", [LEAVE])
    router = FakeRouter(policy("leave", question="Do contractors get sick leave?"))
    history = [("user", "How much sick leave do I get?"), ("assistant", "12 days")]

    Orchestrator(router, agents(leave), None).ask("What about contractors?", history)

    assert "How much sick leave do I get?" in router.calls[0][1]["content"]
    assert leave.questions == ["leave: Do contractors get sick leave?"]


def test_multi_domain_answers_are_combined_with_valid_citations_only():
    leave = FakeAgent("leave", f"Sick days apply [{LEAVE.file}, p. 2]", [LEAVE])
    travel = FakeAgent("travel", f"Hotel is covered [{TRAVEL.file}, p. 1]", [TRAVEL])
    writer = ScriptedModel(replies=[
        f"Sick days apply 【{LEAVE.file}, p. 2】 and the hotel is covered "
        f"[{TRAVEL.file}, p. 1] [{DOCUMENTS['eeo']}, p. 1]."
    ])

    reply = Orchestrator(FakeRouter(policy("leave", "travel", "leave")),
                         agents(leave, travel), writer).ask("q", [])

    assert reply.answer == (f"Sick days apply [{LEAVE.file}, p. 2] and the hotel is covered "
                            f"[{TRAVEL.file}, p. 1].")
    assert reply.citations == [LEAVE, TRAVEL]
    assert reply.domains == ["leave", "travel"]


def test_one_failed_agent_gives_partial_answer():
    leave = FakeAgent("leave", f"Ten days [{LEAVE.file}, p. 2]", [LEAVE])
    travel = FakeAgent("travel", error=TimeoutError())

    reply = Orchestrator(FakeRouter(policy("leave", "travel")), agents(leave, travel), None).ask("q", [])

    assert reply.answer.startswith(f"Ten days [{LEAVE.file}, p. 2]")
    assert "travel policy could not be checked" in reply.answer
    assert reply.citations == [LEAVE]


def test_all_agents_failing_raises_the_error():
    leave = FakeAgent("leave", error=TimeoutError())
    with pytest.raises(TimeoutError):
        Orchestrator(FakeRouter(policy("leave")), agents(leave), None).ask("q", [])
