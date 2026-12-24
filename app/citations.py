import re
from dataclasses import dataclass

NOT_FOUND = "I could not find this in the indexed HR policies."

# Some models write citations with 【】 instead of square brackets.
CITATION = re.compile(r"[\[【]([^\[\]【】]+?\.pdf),\s*p\.\s*(\d+)[\]】]")


@dataclass(frozen=True)
class Citation:
    file: str
    page: int


def validate_citations(answer: str, retrieved: set[Citation]) -> tuple[str, list[Citation]]:
    """Keep citations that match retrieved pages and remove any the model invented."""
    kept: list[Citation] = []

    def check(match: re.Match) -> str:
        citation = Citation(match.group(1).strip(), int(match.group(2)))
        if citation not in retrieved:
            return "\x00"
        if citation not in kept:
            kept.append(citation)
        return f"[{citation.file}, p. {citation.page}]"

    cleaned = re.sub(r"[ \t\u00a0\u202f]*\x00", "", CITATION.sub(check, answer))
    return cleaned.strip(), kept
