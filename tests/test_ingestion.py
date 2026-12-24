import logging
from dataclasses import replace

import faiss
import pytest

from app import search as search_cli
from app import store
from app.config import DOCUMENTS
from app.ingest import IngestError, ingest
from conftest import FakeEmbedder, make_pdf


def test_builds_hnsw_indexes_with_page_metadata(settings):
    (settings.policy_dir / "05_Data_Privacy.pdf").write_bytes(b"must never be read")

    assert ingest(settings, FakeEmbedder) == "built"

    directory = store.check_ready(settings)
    assert sorted(p.stem for p in directory.glob("*.faiss")) == sorted(DOCUMENTS)
    index = faiss.read_index(str(directory / "leave.faiss"))
    assert isinstance(index, faiss.IndexHNSWFlat)
    query = FakeEmbedder().embed_query("leave appendix page two")
    results = store.search(directory, "leave", query, top_k=8)
    assert [r.page for r in results] == [2, 1]
    assert all(r.file == DOCUMENTS["leave"] for r in results)
    assert "Second paragraph" not in results[0].text


def test_skips_unchanged_and_rebuilds_after_change(settings):
    ingest(settings, FakeEmbedder)
    assert ingest(settings, FakeEmbedder) == "skipped"
    assert ingest(replace(settings, chunk_size=300), FakeEmbedder) == "built"

    make_pdf(settings.policy_dir / DOCUMENTS["travel"], [["Updated travel text."]])
    with pytest.raises(store.IndexNotReadyError, match="out of date"):
        store.check_ready(settings)
    assert ingest(settings, FakeEmbedder) == "built"


@pytest.mark.parametrize("damage, message", [
    (lambda path: path.unlink(), "Missing policy file"),
    (lambda path: path.write_bytes(b"not a pdf"), "Cannot read"),
    (lambda path: make_pdf(path, [[]]), "No extractable text"),
])
def test_bad_file_fails_and_keeps_previous_index(settings, damage, message):
    ingest(settings, FakeEmbedder)
    before = store.stored_fingerprint(store.index_dir(settings))
    damage(settings.policy_dir / DOCUMENTS["eeo"])

    with pytest.raises(IngestError, match=message) as failure:
        ingest(settings, FakeEmbedder)

    assert DOCUMENTS["eeo"] in str(failure.value)
    assert store.stored_fingerprint(store.index_dir(settings)) == before


def test_warns_when_page_has_no_delimiter(settings, caplog):
    make_pdf(settings.policy_dir / DOCUMENTS["conduct"], [["Only one paragraph."]])
    with caplog.at_level(logging.WARNING, logger="app"):
        ingest(settings, FakeEmbedder)
    assert f"no_delimiter file={DOCUMENTS['conduct']} page=1" in caplog.text


def test_search_cli_reports_missing_index(settings, monkeypatch, capsys):
    monkeypatch.setattr(search_cli, "load_settings", lambda: settings)

    assert search_cli.main(["--domain", "leave", "private question"]) == 1

    assert "python -m app.ingest" in capsys.readouterr().err
    assert "private question" not in (settings.log_dir / "app.log").read_text(encoding="utf-8")
