"""The eight agent tools. Each sub-agent gets its own search tool plus shared helpers."""
import logging
from dataclasses import dataclass, field

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.citations import Citation
from app.store import DEFAULT_TOP_K, MAX_TOP_K, PolicyLibrary

logger = logging.getLogger("app.tools")

SEARCH_TOOLS = {
    "governance": ("search_governance_index",
                   "Search the master index for policy ownership, governance and which policy applies."),
    "conduct": ("search_code_of_conduct",
                "Search rules on business conduct, ethics and misconduct reporting."),
    "eeo": ("search_eeo_antiharassment",
            "Search rules on equal opportunity, discrimination, harassment and complaints."),
    "leave": ("search_leave_flexwork",
              "Search rules on leave, attendance and flexible work."),
    "travel": ("search_travel_expense",
               "Search rules on business travel, expenses and reimbursement."),
    "compensation": ("search_compensation_payroll",
                     "Search rules on compensation, benefits and payroll."),
}


class SearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=500, description="What to look for, in plain words.")
    # No schema maximum: Groq rejects the whole model turn if an argument breaks the schema.
    top_k: int = Field(DEFAULT_TOP_K, description=f"Number of passages to return, 1 to {MAX_TOP_K}.")


class PageInput(BaseModel):
    domain: str = Field(description="Domain key of the policy document, for example 'leave'.")
    page: int = Field(description="Page number from a search result.")


@dataclass
class ToolTrace:
    """What one sub-agent retrieved during one request, in retrieval order."""
    retrieved: dict[Citation, None] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    def add(self, citation: Citation) -> None:
        self.retrieved.setdefault(citation, None)


def _format(results) -> str:
    if not results:
        return "No matching passages."
    return "\n\n".join(
        f"[{r.file}, p. {r.page}] (score {r.score:.2f})\n{r.text}" for r in results
    )


def build_tools(library: PolicyLibrary, domain: str, trace: ToolTrace) -> list[StructuredTool]:
    name, description = SEARCH_TOOLS[domain]

    def search(query: str, top_k: int = DEFAULT_TOP_K) -> str:
        trace.calls.append(name)
        results = library.search(domain, query, min(max(top_k, 1), MAX_TOP_K))
        for r in results:
            trace.add(Citation(r.file, r.page))
        logger.info("tool=%s results=%d", name, len(results))
        return _format(results)

    def get_policy_page(domain: str, page: int) -> str:
        trace.calls.append("get_policy_page")
        if domain != own_domain:
            logger.warning("tool=get_policy_page rejected=other_domain")
            return f"Refused: you may only read the '{own_domain}' policy."
        try:
            text = library.page(domain, page)
        except ValueError as error:
            return f"Error: {error}"
        file = library.documents[domain].file
        trace.add(Citation(file, page))
        logger.info("tool=get_policy_page page=%d", page)
        return f"[{file}, p. {page}]\n{text}"

    def list_policy_documents() -> str:
        trace.calls.append("list_policy_documents")
        return "\n".join(f"{d.domain}: {d.file} ({d.pages} pages)"
                         for d in library.documents.values())

    own_domain = domain
    tools = [
        StructuredTool.from_function(search, name=name, description=description,
                                     args_schema=SearchInput),
        StructuredTool.from_function(
            get_policy_page, name="get_policy_page", args_schema=PageInput,
            description="Read the full text of a cited page to get context around a search result.",
        ),
    ]
    if domain == "governance":
        tools.append(StructuredTool.from_function(
            list_policy_documents, name="list_policy_documents",
            description="List the indexed policy documents and page counts.",
        ))
    return tools
