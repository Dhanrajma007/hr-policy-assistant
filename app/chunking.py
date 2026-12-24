import re
from collections.abc import Callable

# Returns the (start, end) character offsets of each token in a text.
TokenSpans = Callable[[str], list[tuple[int, int]]]

JOINER = "\n\n"


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Layout extraction pads with spaces; two are enough to keep table columns apart.
    return "\n".join(re.sub(r"[ \t]{2,}", "  ", line.strip()) for line in text.split("\n"))


def split_paragraphs(text: str, delimiter: str) -> list[str]:
    return [part.strip() for part in normalize(text).split(delimiter) if part.strip()]


def clean_page(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", normalize(text)).strip()


def _split_by_tokens(text: str, limit: int, token_spans: TokenSpans) -> list[str]:
    spans = token_spans(text)
    pieces, first = [], 0
    while first < len(spans):
        last = min(first + limit, len(spans))
        # Prefer to cut between words rather than inside one.
        cut = last
        while cut < len(spans) and cut > first + 1 and spans[cut - 1][1] == spans[cut][0]:
            cut -= 1
        if cut > first + 1:
            last = cut
        pieces.append(text[spans[first][0]:spans[last - 1][1]])
        first = last
    return pieces


def _split_long(paragraph: str, limit: int, token_spans: TokenSpans) -> list[str]:
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        candidate = f"{current} {sentence}".strip()
        if len(token_spans(candidate)) <= limit:
            current = candidate
            continue
        if current:
            pieces.append(current)
        current = ""
        if len(token_spans(sentence)) <= limit:
            current = sentence
        else:
            pieces.extend(_split_by_tokens(sentence, limit, token_spans))
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, count: int, token_spans: TokenSpans) -> str:
    if count == 0:
        return ""
    spans = token_spans(text)
    if len(spans) <= count:
        return text
    start = spans[-count][0]
    # Move forward to a word boundary so the overlap never starts mid-word.
    while start < len(text) and not text[start - 1].isspace():
        start += 1
    return text[start:].strip()


def chunk_page(
    text: str,
    token_spans: TokenSpans,
    size: int,
    overlap: int,
    delimiter: str = JOINER,
) -> list[str]:
    """Pack whole paragraphs into chunks of at most `size` tokens, overlap included."""
    limit = size - overlap
    pieces: list[str] = []
    for paragraph in split_paragraphs(text, delimiter):
        if len(token_spans(paragraph)) <= limit:
            pieces.append(paragraph)
        else:
            pieces.extend(_split_long(paragraph, limit, token_spans))

    chunks: list[str] = []
    current, has_new = "", False
    for piece in pieces:
        candidate = JOINER.join(filter(None, [current, piece]))
        if has_new and len(token_spans(candidate)) > size:
            chunks.append(current)
            candidate = JOINER.join(filter(None, [_tail(current, overlap, token_spans), piece]))
        current, has_new = candidate, True
    if has_new:
        chunks.append(current)
    return chunks
