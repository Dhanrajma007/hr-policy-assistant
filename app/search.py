"""Search one policy index: python -m app.search --domain leave "parental leave" """
import argparse
import logging
import sys
import time

from app import store
from app.config import DOCUMENTS, load_settings
from app.logging_setup import setup_logging

logger = logging.getLogger("app.search")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.search", description="Search a policy index.")
    parser.add_argument("query")
    parser.add_argument("--domain", required=True, choices=list(DOCUMENTS))
    parser.add_argument("--top-k", type=int, default=store.DEFAULT_TOP_K,
                        choices=range(1, store.MAX_TOP_K + 1))
    args = parser.parse_args(argv)
    if not args.query.strip() or len(args.query) > 1000:
        parser.error("query must be 1 to 1000 characters")

    try:
        settings = load_settings()
        setup_logging(settings.log_dir)
        directory = store.check_ready(settings)
        from app.embeddings import Embedder

        embedder = Embedder(settings.embed_model)
        started = time.monotonic()
        results = store.search(directory, args.domain, embedder.embed_query(args.query), args.top_k)
    except (store.IndexNotReadyError, ValueError) as error:
        logger.error("search_failed error=%s", type(error).__name__)
        print(error, file=sys.stderr)
        return 1
    except Exception as error:
        logger.error("search_failed error=%s", type(error).__name__)
        print(f"Search failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    logger.info("search domain=%s results=%d ms=%.0f",
                args.domain, len(results), (time.monotonic() - started) * 1000)
    for rank, result in enumerate(results, start=1):
        print(f"\n#{rank}  score={result.score:.3f}  [{result.file}, p. {result.page}]")
        print(result.text[:600] + ("..." if len(result.text) > 600 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
