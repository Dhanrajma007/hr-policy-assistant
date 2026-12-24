from dataclasses import dataclass

from app.agents import SubAgent
from app.citations import Citation


@dataclass(frozen=True)
class Reply:
    answer: str
    citations: list[Citation]
    domains: list[str]


class SingleAgentAssistant:
    """Milestone 2: every question goes to one sub-agent."""

    def __init__(self, agent: SubAgent):
        self.agent = agent

    def ask(self, question: str, history: list[tuple[str, str]]) -> Reply:
        result = self.agent.answer(question)
        return Reply(result.answer, result.citations, [result.domain])
