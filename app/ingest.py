"""Build the policy indexes: python -m app.ingest"""
import logging
import shutil
import sys
import time

from pypdf import PdfReader

from app import store
from app.chunking import chunk_page, clean_page, split_paragraphs
from app.config import DOCUMENTS, Settings, load_settings
from app.logging_setup import setup_logging

# Named explicitly: under `python -m`, __name__ is "__main__" and INFO would be dropped.
logger = logging.getLogger("app.ingest")


class IngestError(Exception):
    pass


def extract_pages(settings: Settings, name: str) -> list[str]:
    path = settings.policy_dir / name
    if not path.is_file():
        raise IngestError(f"Missing policy file: {name}")
    try:
        pages = [p.extract_text(extraction_mode="layout") or "" for p in PdfReader(path).pages]
    except Exception as error:  # pypdf raises many unrelated types for damaged files
        raise IngestError(f"Cannot read {name}: {type(error).__name__}") from error
    if not any(page.strip() for page in pages):
        raise IngestError(f"No extractable text in {name}")
    return pages


def chunk_document(settings: Settings, name: str, pages: list[str], token_spans):
    chunks, paragraphs = [], 0
    for number, text in enumerate(pages, start=1):
        count = len(split_paragraphs(text, settings.chunk_delimiter))
        if count == 1:
            logger.warning("no_delimiter file=%s page=%d", name, number)
        paragraphs += count
        chunks.extend(
            (number, chunk)
            for chunk in chunk_page(text, token_spans, settings.chunk_size,
                                    settings.chunk_overlap, settings.chunk_delimiter)
        )
    logger.info("chunked file=%s pages=%d paragraphs=%d chunks=%d",
                name, len(pages), paragraphs, len(chunks))
    return chunks


def ingest(settings: Settings, embedder_factory) -> str:
    """Rebuild the index if needed. Returns "built" or "skipped".

    The previous index stays in place unless every document succeeds.
    """
    started = time.monotonic()
    # Read every file first so a bad one fails before the model is loaded.
    pages = {domain: extract_pages(settings, name) for domain, name in DOCUMENTS.items()}
    stamp = store.fingerprint(settings)
    target = store.index_dir(settings)
    if store.stored_fingerprint(target) == stamp:
        logger.info("index_unchanged")
        return "skipped"

    embedder = embedder_factory(settings.embed_model)
    documents = []
    for domain, name in DOCUMENTS.items():
        chunks = chunk_document(settings, name, pages[domain], embedder.token_spans)
        documents.append({
            "domain": domain,
            "file": name,
            "pages": len(pages[domain]),
            "page_texts": [clean_page(text) for text in pages[domain]],
            "chunks": chunks,
            "vectors": embedder.embed_documents([text for _, text in chunks]),
        })

    staging = settings.data_dir / "index.tmp"
    previous = settings.data_dir / "index.old"
    for leftover in (staging, previous):
        shutil.rmtree(leftover, ignore_errors=True)
    store.write_index(staging, documents, stamp)
    if target.exists():
        target.rename(previous)
    staging.rename(target)
    shutil.rmtree(previous, ignore_errors=True)
    logger.info("index_built chunks=%d seconds=%.1f",
                sum(len(d["chunks"]) for d in documents), time.monotonic() - started)
    return "built"


def main() -> int:
    try:
        settings = load_settings()
        setup_logging(settings.log_dir)
        from app.embeddings import Embedder

        result = ingest(settings, Embedder)
    except (IngestError, ValueError) as error:
        logger.error("ingest_failed error=%s", type(error).__name__)
        print(f"Ingestion failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        logger.error("ingest_failed error=%s", type(error).__name__)
        print(f"Ingestion failed unexpectedly: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"Index {result}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
