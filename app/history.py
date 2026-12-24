import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from app.citations import Citation

HISTORY_MESSAGES = 6


class AnswerCache:
    """Reuses answers to identical opening questions, so repeats cost no Groq requests.

    Keys include the index fingerprint, so rebuilding the index invalidates old answers.
    """

    def __init__(self, path: Path, max_age_seconds: float):
        self.path = path
        self.max_age = max_age_seconds
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS answer_cache (
                key TEXT PRIMARY KEY, reply TEXT NOT NULL, created REAL NOT NULL)""")

    @staticmethod
    def key(index_stamp: str, question: str) -> str:
        normalized = re.sub(r"\s+", " ", question.strip().lower()).rstrip("?.! ")
        return hashlib.sha256(f"{index_stamp}\n{normalized}".encode()).hexdigest()

    def get(self, key: str):
        from app.orchestrator import Reply

        if self.max_age <= 0:
            return None
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT reply FROM answer_cache WHERE key = ? AND created > ?",
                             (key, time.time() - self.max_age)).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        return Reply(data["answer"], [Citation(*c) for c in data["citations"]], data["domains"])

    def put(self, key: str, reply) -> None:
        if self.max_age <= 0:
            return
        data = {"answer": reply.answer, "domains": reply.domains,
                "citations": [[c.file, c.page] for c in reply.citations]}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO answer_cache VALUES (?, ?, ?)",
                       (key, json.dumps(data), time.time()))


class ChatHistory:
    """Keeps the last few messages of each session in SQLite."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                created REAL NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS by_session ON messages (session_id, created)")

    def recent(self, session_id: str) -> list[tuple[str, str]]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? "
                "ORDER BY created DESC, rowid DESC LIMIT ?",
                (session_id, HISTORY_MESSAGES),
            ).fetchall()
        return rows[::-1]

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        now = time.time()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("INSERT INTO messages VALUES (?, ?, ?, ?)",
                           [(session_id, "user", question, now), (session_id, "assistant", answer, now)])
            db.execute(
                "DELETE FROM messages WHERE session_id = ? AND rowid NOT IN ("
                "SELECT rowid FROM messages WHERE session_id = ? "
                "ORDER BY created DESC, rowid DESC LIMIT ?)",
                (session_id, session_id, HISTORY_MESSAGES),
            )
