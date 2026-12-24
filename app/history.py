import sqlite3
import time
from contextlib import closing
from pathlib import Path

HISTORY_MESSAGES = 6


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
