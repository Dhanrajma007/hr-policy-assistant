import pytest
from langgraph.errors import GraphRecursionError

from app.agents import SubAgent
from app.citations import NOT_FOUND, Citation
from app.config import DOCUMENTS
from conftest import ScriptedModel, tool_call

LEAVE = DOCUMENTS["leave"]
TRAVEL = DOCUMENTS["travel"]


def test_keeps_retrieved_citations_and_drops_invented_ones(library):
    seen = {}

    def final(messages):
        seen["tool_outputs"] = [m.content for m in messages if m.type == "tool"]
        return f"Two weeks notice [{LEAVE}, p. 2]. Also [{TRAVEL}, p. 1] and [made_up.pdf, p. 9]."

    model = ScriptedModel(replies=[
        tool_call("search_leave_flexwork", query="leave appendix page two", top_k=50),
        tool_call("get_policy_page", domain="travel", page=1),
        final,
    ])
    result = SubAgent("leave", model, library).answer("How much notice?")

    assert result.answer == f"Two weeks notice [{LEAVE}, p. 2]. Also and."
    assert result.citations == [Citation(LEAVE, 2)]
    assert result.tool_calls == ["search_leave_flexwork", "get_policy_page"]
    assert seen["tool_outputs"][1].startswith("Refused")


def test_answer_without_inline_citations_cites_pages_read(library):
    model = ScriptedModel(replies=[
        tool_call("search_leave_flexwork", query="leave appendix page two", top_k=1),
        "Two weeks notice is needed.",
    ])
    result = SubAgent("leave", model, library).answer("How much notice?")
    assert result.citations == [Citation(LEAVE, 2)]


def test_not_found_answer_has_no_citations(library):
    model = ScriptedModel(replies=[
        tool_call("search_leave_flexwork", query="pets"),
        f"{NOT_FOUND} [{LEAVE}, p. 1]",
    ])
    result = SubAgent("leave", model, library).answer("Can I bring my dog?")
    assert (result.answer, result.citations) == (NOT_FOUND, [])


def test_tool_loop_stops_at_step_limit(library):
    model = ScriptedModel(replies=[tool_call("search_leave_flexwork", query="again") for _ in range(50)])
    with pytest.raises(GraphRecursionError):
        SubAgent("leave", model, library).answer("loop")
