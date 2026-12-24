"""Uses the real embedding model and policy PDFs: pytest -m live"""
from dataclasses import replace

import faiss
import pytest

from app import store
from app.config import DOCUMENTS, load_settings
from app.embeddings import Embedder
from app.ingest import ingest

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    settings = replace(load_settings(), data_dir=tmp_path_factory.mktemp("data"))
    embedder = Embedder(settings.embed_model)
    ingest(settings, lambda _: embedder)
    return store.check_ready(settings), embedder, settings


def test_indexes_are_hnsw_with_1024_dimensions(built):
    directory, embedder, settings = built
    for domain in DOCUMENTS:
        index = faiss.read_index(str(directory / f"{domain}.faiss"))
        assert isinstance(index, faiss.IndexHNSWFlat)
        assert index.d == 1024
        for result in store.search(directory, domain, embedder.embed_query("policy"), 8):
            assert len(embedder.token_spans(result.text)) <= settings.chunk_size


@pytest.mark.parametrize("domain, query, expected", [
    ("governance", "who owns each HR policy", "Policy"),
    ("conduct", "accepting gifts from vendors", "gift"),
    ("eeo", "how to report harassment", "harass"),
    ("leave", "parental leave entitlement", "parental"),
    ("travel", "deadline for submitting expense reports", "expense"),
    ("compensation", "when is payroll paid", "payroll"),
])
def test_top_results_are_relevant(built, domain, query, expected):
    directory, embedder, _ = built
    results = store.search(directory, domain, embedder.embed_query(query), 3)
    assert any(expected.lower() in r.text.lower() for r in results)
