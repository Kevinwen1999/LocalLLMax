"""The SQLite store: managed conversations' transcripts and the global memory."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
-- Every message of a conversation, word for word (reasoning included), as JSON.
CREATE TABLE IF NOT EXISTS transcript (
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    seq INTEGER NOT NULL,
    message TEXT NOT NULL,
    PRIMARY KEY (conversation_id, seq)
);
CREATE TABLE IF NOT EXISTS global_memory (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    text TEXT NOT NULL
);
"""


class Store:
    """One SQLite file. Calls are short and the proxy runs one generation at a time, so a
    single connection used from the event loop is enough."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def transcript(self, conversation_id: str) -> list[dict[str, Any]] | None:
        """The conversation's messages in order, or None if there is no such conversation."""
        if not self._db.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
            return None
        rows = self._db.execute(
            "SELECT message FROM transcript WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
        )
        return [json.loads(message) for (message,) in rows]

    def append(self, conversation_id: str, messages: list[dict[str, Any]]) -> None:
        """Add messages to the end of a conversation's transcript, creating the conversation if needed."""
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO conversations (id) VALUES (?)", (conversation_id,))
            (start,) = self._db.execute(
                "SELECT COUNT(*) FROM transcript WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            self._db.executemany(
                "INSERT INTO transcript (conversation_id, seq, message) VALUES (?, ?, ?)",
                [(conversation_id, start + i, json.dumps(m, ensure_ascii=False)) for i, m in enumerate(messages)],
            )

    def global_memory(self) -> str:
        row = self._db.execute("SELECT text FROM global_memory WHERE id = 1").fetchone()
        return row[0] if row else ""

    def set_global_memory(self, text: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO global_memory (id, text) VALUES (1, ?) ON CONFLICT (id) DO UPDATE SET text = excluded.text",
                (text,),
            )
