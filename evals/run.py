"""Evaluate the bot against evals/dataset.jsonl.

python -m evals.run                      # retrieval only: no LLM calls
python -m evals.run --full               # end to end through the API (uses Groq quota)
python -m evals.run --full --ids leave-sick,greeting --delay 20
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from app.config import DOCUMENTS, load_settings
from app.orchestrator import FIXED_REPLIES

DATASET = Path(__file__).with_name("dataset.jsonl")
RESULTS = Path(__file__).with_name("results")


def load(ids: set[str] | None) -> list[dict]:
    items = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [item for item in items if not ids or item["id"] in ids]


def expected_citations(item) -> set[tuple[str, int]]:
    return {(DOCUMENTS[domain], page) for domain, pages in item.get("expect", {}).items() for page in pages}


def run_retrieval(items, top_k: int) -> list[dict]:
    from app import store
    from app.embeddings import Embedder

    settings = load_settings()
    library = store.PolicyLibrary(store.check_ready(settings), Embedder(settings.embed_model))
    rows = []
    for item in items:
        for domain, pages in item.get("expect", {}).items():
            results = library.search(domain, item["question"], top_k)
            ranks = [rank for rank, r in enumerate(results, start=1) if r.page in pages]
            rows.append({"id": item["id"], "domain": domain, "hit": bool(ranks),
                         "reciprocal_rank": 1 / ranks[0] if ranks else 0.0})
    return rows


def score_reply(item, reply: dict) -> dict:
    cited = {(c["file"], c["page"]) for c in reply.get("citations", [])}
    kind = item["type"]
    if kind == "policy":
        route_ok = set(item["expect"]) <= set(reply.get("domains", []))
        citation_ok = bool(cited & expected_citations(item))
        answer = reply.get("answer", "").lower()
        keyword_ok = all(word.lower() in answer for word in item.get("keywords", []))
    elif kind == "not_found":
        route_ok, citation_ok, keyword_ok = True, not cited, True
    else:
        route_ok = reply.get("answer") == FIXED_REPLIES[kind]
        citation_ok, keyword_ok = not cited, True
    return {"route_ok": route_ok, "citation_ok": citation_ok, "keyword_ok": keyword_ok}


def run_full(items, delay: float) -> list[dict]:
    from fastapi.testclient import TestClient

    from app.main import create_app

    rows = []
    with TestClient(create_app()) as client:
        for number, item in enumerate(items):
            if number and delay:
                time.sleep(delay)
            started = time.monotonic()
            response = client.post("/chat", json={"question": item["question"]})
            seconds = time.monotonic() - started
            row = {"id": item["id"], "type": item["type"], "status": response.status_code,
                   "seconds": round(seconds, 1)}
            if response.status_code == 200:
                reply = response.json()
                row |= score_reply(item, reply) | {"domains": reply["domains"],
                                                   "citations": len(reply["citations"])}
            else:
                row |= {"route_ok": False, "citation_ok": False, "keyword_ok": False}
            rows.append(row)
            print(f"{item['id']:<20} status={row['status']} route={row['route_ok']} "
                  f"citation={row['citation_ok']} keywords={row['keyword_ok']} {row['seconds']}s",
                  flush=True)
    return rows


def rate(rows, key) -> str:
    passed = sum(r[key] for r in rows)
    return f"{passed}/{len(rows)} ({100 * passed / len(rows):.0f}%)"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument("--full", action="store_true", help="Call the LLM through the API.")
    parser.add_argument("--ids", help="Comma-separated item ids to run.")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0,
                        help="Seconds between questions, to stay under Groq's per-minute limit.")
    args = parser.parse_args(argv)
    items = load(set(args.ids.split(",")) if args.ids else None)
    if not items:
        parser.error("No matching dataset items.")

    if args.full:
        rows = run_full(items, args.delay)
        summary = {
            "routing": rate(rows, "route_ok"),
            "citations": rate(rows, "citation_ok"),
            "keywords": rate(rows, "keyword_ok"),
            "median_seconds": statistics.median(r["seconds"] for r in rows),
        }
    else:
        rows = run_retrieval([i for i in items if i["type"] == "policy"], args.top_k)
        if not rows:
            parser.error("Retrieval eval needs at least one policy item.")
        for row in rows:
            print(f"{row['id']:<20} {row['domain']:<13} hit={row['hit']} rr={row['reciprocal_rank']:.2f}")
        summary = {f"hit@{args.top_k}": rate(rows, "hit"),
                   "mrr": round(statistics.mean(r["reciprocal_rank"] for r in rows), 3)}

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{'full' if args.full else 'retrieval'}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print("\nSummary:", json.dumps(summary))
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
