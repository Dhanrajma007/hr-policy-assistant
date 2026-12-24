import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from app.config import DOCUMENTS, Settings

HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64
DEFAULT_TOP_K = 4
MAX_TOP_K = 8
SCHEMA_VERSION = 2


class IndexNotReadyError(Exception):
    pass


@dataclass(frozen=True)
class SearchResult:
    text: str
    file: str
    page: int
    score: float


def index_dir(settings: Settings) -> Path:
    return settings.data_dir / "index"


def fingerprint(settings: Settings) -> str:
    """Identify everything that, when changed, requires a rebuild."""
    return json.dumps({
        "files": {
            domain: hashlib.sha256((settings.policy_dir / name).read_bytes()).hexdigest()
            for domain, name in DOCUMENTS.items()
        },
        "model": settings.embed_model,
        "delimiter": settings.chunk_delimiter,
        "size": settings.chunk_size,
        "overlap": settings.chunk_overlap,
        "hnsw": [HNSW_M, HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH],
        "schema": SCHEMA_VERSION,
    }, sort_keys=True)


def stored_fingerprint(directory: Path) -> str | None:
    database = directory / "policies.db"
    if not database.is_file() or not all((directory / f"{d}.faiss").is_file() for d in DOCUMENTS):
        return None
    try:
        with closing(sqlite3.connect(database)) as db:
            row = db.execute("SELECT value FROM meta WHERE key = 'fingerprint'").fetchone()
    except sqlite3.DatabaseError:
        return None
    return row[0] if row else None


def build_hnsw(vectors: np.ndarray) -> faiss.IndexHNSWFlat:
    index = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.hnsw.efSearch = HNSW_EF_SEARCH
    index.add(vectors)
    return index


def write_index(directory: Path, documents: list[dict], stamp: str) -> None:
    """Write one FAISS file per domain plus the SQLite metadata into `directory`."""
    directory.mkdir(parents=True)
    with closing(sqlite3.connect(directory / "policies.db")) as db, db:
        db.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE documents (domain TEXT PRIMARY KEY, file TEXT NOT NULL,
                                    pages INTEGER NOT NULL);
            CREATE TABLE chunks (domain TEXT NOT NULL, position INTEGER NOT NULL,
                                 page INTEGER NOT NULL, text TEXT NOT NULL,
                                 PRIMARY KEY (domain, position));
            CREATE TABLE pages (domain TEXT NOT NULL, page INTEGER NOT NULL,
                                text TEXT NOT NULL, PRIMARY KEY (domain, page));
        """)
        for doc in documents:
            db.execute("INSERT INTO documents VALUES (?, ?, ?)",
                       (doc["domain"], doc["file"], doc["pages"]))
            db.executemany(
                "INSERT INTO pages VALUES (?, ?, ?)",
                [(doc["domain"], number, text)
                 for number, text in enumerate(doc["page_texts"], start=1)],
            )
            db.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                [(doc["domain"], position, page, text)
                 for position, (page, text) in enumerate(doc["chunks"])],
            )
            faiss.write_index(build_hnsw(doc["vectors"]), str(directory / f"{doc['domain']}.faiss"))
        db.execute("INSERT INTO meta VALUES ('fingerprint', ?)", (stamp,))


def check_ready(settings: Settings) -> Path:
    directory = index_dir(settings)
    stored = stored_fingerprint(directory)
    if stored is None:
        raise IndexNotReadyError("No index found. Run: python -m app.ingest")
    try:
        current = fingerprint(settings)
    except OSError as error:
        raise IndexNotReadyError(f"Cannot read policy file: {error.filename}") from error
    if stored != current:
        raise IndexNotReadyError("Index is out of date. Run: python -m app.ingest")
    return directory


def search(directory: Path, domain: str, query_vector: np.ndarray,
           top_k: int = DEFAULT_TOP_K, index: faiss.Index | None = None) -> list[SearchResult]:
    if domain not in DOCUMENTS:
        raise ValueError(f"Unknown domain: {domain}")
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
    if index is None:
        index = faiss.read_index(str(directory / f"{domain}.faiss"))
    scores, positions = index.search(query_vector, min(top_k, index.ntotal))
    results = []
    with closing(sqlite3.connect(directory / "policies.db")) as db:
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            file, page, text = db.execute(
                "SELECT d.file, c.page, c.text FROM chunks c JOIN documents d USING (domain) "
                "WHERE c.domain = ? AND c.position = ?",
                (domain, int(position)),
            ).fetchone()
            results.append(SearchResult(text, file, page, float(score)))
    return results


@dataclass(frozen=True)
class PolicyDocument:
    domain: str
    file: str
    pages: int


class PolicyLibrary:
    """Read-only access to a built index, loaded once and shared across requests."""

    def __init__(self, directory: Path, embedder):
        self.directory = directory
        self.embedder = embedder
        self.indexes = {d: faiss.read_index(str(directory / f"{d}.faiss")) for d in DOCUMENTS}
        with closing(sqlite3.connect(directory / "policies.db")) as db:
            rows = db.execute("SELECT domain, file, pages FROM documents").fetchall()
        self.documents = {domain: PolicyDocument(domain, file, pages) for domain, file, pages in rows}

    def search(self, domain: str, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        if domain not in DOCUMENTS:
            raise ValueError(f"Unknown domain: {domain}")
        return search(self.directory, domain, self.embedder.embed_query(query), top_k,
                      self.indexes[domain])

    def page(self, domain: str, page: int) -> str:
        document = self.documents.get(domain)
        if document is None:
            raise ValueError(f"Unknown domain: {domain}")
        if not 1 <= page <= document.pages:
            raise ValueError(f"{document.file} has pages 1 to {document.pages}")
        with closing(sqlite3.connect(self.directory / "policies.db")) as db:
            return db.execute("SELECT text FROM pages WHERE domain = ? AND page = ?",
                              (domain, page)).fetchone()[0]
