from app.chunking import chunk_page, split_paragraphs
from conftest import word_spans


def paragraph(label, words):
    return " ".join(f"{label}{i}" for i in range(words))


def test_packs_whole_paragraphs_with_exact_overlap():
    text = "\n   \n".join(paragraph(label, 150) for label in "abcd")
    chunks = chunk_page(text, word_spans, size=400, overlap=80)

    assert all(len(word_spans(chunk)) <= 400 for chunk in chunks)
    assert chunks[0] == f"{paragraph('a', 150)}\n\n{paragraph('b', 150)}"
    for previous, following in zip(chunks, chunks[1:]):
        assert following.split()[:80] == previous.split()[-80:]


def test_oversized_paragraph_is_split_at_sentences_then_tokens():
    sentences = " ".join(paragraph(f"s{n}w", 99) + " end." for n in range(5))
    unbroken = paragraph("x", 900)
    chunks = chunk_page(f"{sentences}\n\n{unbroken}", word_spans, size=400, overlap=80)

    assert all(len(word_spans(chunk)) <= 400 for chunk in chunks)
    assert chunks[0].endswith("end.")
    words = {word for chunk in chunks for word in chunk.split()}
    assert set(unbroken.split()) <= words and set(sentences.split()) <= words


def test_custom_delimiter_and_empty_page():
    assert split_paragraphs("one\n###\ntwo", "###") == ["one", "two"]
    assert chunk_page("  \n\n  ", word_spans, size=400, overlap=80) == []
