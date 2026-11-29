"""The SQLite store: managed conversations' transcripts, branches, summaries, core memory and
snapshots, and the global memory."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    -- A branch shares its parent's first branch_point messages (copied into its own transcript).
    parent_id TEXT REFERENCES conversations(id),
    branch_point INTEGER,
    -- Compaction folds the transcript's messages before compacted_through (after the system
    -- prompt) into the summary; the model sees the summary instead of them.
    summary TEXT NOT NULL DEFAULT '',
    compacted_through INTEGER NOT NULL DEFAULT 0,
    -- The conversation's core memory: a JSON list of facts, also changed only by compaction.
    core_memory TEXT NOT NULL DEFAULT '[]'
);
-- Every message of a conversation, word for word (reasoning included), as JSON.
-- prefix_hash fingerprints the messages up to and including this one, so the longest stored
-- prefix of an incoming history is one indexed lookup.
CREATE TABLE IF NOT EXISTS transcript (
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    seq INTEGER NOT NULL,
    message TEXT NOT NULL,
    prefix_hash TEXT,
    PRIMARY KEY (conversation_id, seq)
);
CREATE INDEX IF NOT EXISTS transcript_prefix_hash ON transcript (prefix_hash);
-- The summary and core memory as they stood right after each compaction.
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    compacted_through INTEGER NOT NULL,
    summary TEXT NOT NULL,
    core_memory TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS global_memory (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    text TEXT NOT NULL
);
"""

# Columns added after the first release, for stores created before them. Older transcript rows
# have no prefix hash and so never prefix-match; their conversations still continue by header.
_ADDED_COLUMNS = {
    "conversations": {
        "parent_id": "TEXT REFERENCES conversations(id)",
        "branch_point": "INTEGER",
        "summary": "TEXT NOT NULL DEFAULT ''",
        "compacted_through": "INTEGER NOT NULL DEFAULT 0",
        "core_memory": "TEXT NOT NULL DEFAULT '[]'",
    },
    "transcript": {"prefix_hash": "TEXT"},
    "snapshots": {"core_memory": "TEXT NOT NULL DEFAULT '[]'"},
}


class TranscriptRow(NamedTuple):
    message: dict[str, Any]
    # Fingerprints the transcript up to and including this message.
    prefix_hash: str


@dataclass(frozen=True)
class BranchPoint:
    """Where a branch leaves its parent: it shares the parent's first `shared` messages, and
    starts from `start`, the parent's compaction of them (see Store.latest_snapshot_view)."""

    parent_id: str
    shared: int
    start: CompactedView


@dataclass(frozen=True)
class CompactedView:
    """What compaction has made of a conversation: the summary the model sees instead of the
    transcript's messages before `through` (after the system prompt), and the core memory."""

    summary: str = ""
    through: int = 0
    core_memory: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConversationInfo:
    """What the admin API shows about a conversation; a branch names its parent and branch point."""

    id: str
    created_at: str
    parent_id: str | None
    branch_point: int | None
    message_count: int
    summary: str = ""
    # The transcript's messages before this index, after the system prompt, are in the summary.
    compacted_through: int = 0
    core_memory: tuple[str, ...] = ()

    @property
    def view(self) -> CompactedView:
        return CompactedView(self.summary, self.compacted_through, self.core_memory)


@dataclass(frozen=True)
class Snapshot:
    """The summary and core memory as they stood right after one compaction."""

    id: int
    created_at: str
    compacted_through: int
    summary: str
    core_memory: tuple[str, ...] = ()

    @property
    def view(self) -> CompactedView:
        return CompactedView(self.summary, self.compacted_through, self.core_memory)


@dataclass(frozen=True)
class PrefixMatch:
    """A stored conversation whose first `shared` messages match an incoming history."""

    conversation_id: str
    shared: int
    length: int

    def continued_by(self, message_count: int) -> bool:
        """A history of this many messages extends the whole conversation."""
        return self.shared == self.length < message_count

    def branches_after(self, message_count: int) -> bool:
        """The shared part goes past the history's first `message_count` messages."""
        return self.shared > message_count


class Store:
    """One SQLite file. Calls are short and the proxy runs one generation at a time, so a
    single connection used from the event loop is enough."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._add_missing_columns()
        self._db.executescript(_SCHEMA)

    def _add_missing_columns(self) -> None:
        for table, columns in _ADDED_COLUMNS.items():
            existing = {row[1] for row in self._db.execute(f"PRAGMA table_info({table})")}
            if not existing:
                continue  # a new store: the schema creates the table whole
            for column, definition in columns.items():
                if column not in existing:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def close(self) -> None:
        self._db.close()

    def transcript(self, conversation_id: str) -> list[dict[str, Any]] | None:
        """The conversation's messages in order, or None if there is no such conversation."""
        if self.conversation(conversation_id) is None:
            return None
        rows = self._db.execute(
            "SELECT message FROM transcript WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
        )
        return [json.loads(message) for (message,) in rows]

    def conversation(self, conversation_id: str) -> ConversationInfo | None:
        rows = self._conversation_rows("WHERE c.id = ?", (conversation_id,))
        return rows[0] if rows else None

    def conversations(self) -> list[ConversationInfo]:
        """Every conversation, oldest first."""
        return self._conversation_rows("", ())

    def _conversation_rows(self, where: str, params: tuple[Any, ...]) -> list[ConversationInfo]:
        rows = self._db.execute(
            "SELECT c.id, c.created_at, c.parent_id, c.branch_point,"
            " (SELECT COUNT(*) FROM transcript t WHERE t.conversation_id = c.id), c.summary, c.compacted_through,"
            f" c.core_memory FROM conversations c {where} ORDER BY c.rowid",
            params,
        )
        return [
            ConversationInfo(
                id_, created_at, parent_id, branch_point, count, summary, through, _decode_core_memory(core_memory)
            )
            for id_, created_at, parent_id, branch_point, count, summary, through, core_memory in rows
        ]

    def prefix_matches(self, prefix_hashes: list[str]) -> list[PrefixMatch]:
        """For each conversation sharing a prefix with the history these hashes fingerprint
        (hash i covers messages 0..i), how much it shares; oldest conversation first."""
        if not prefix_hashes:
            return []
        marks = ",".join("?" * len(prefix_hashes))
        rows = self._db.execute(
            "SELECT t.conversation_id, MAX(t.seq) + 1,"
            " (SELECT COUNT(*) FROM transcript a WHERE a.conversation_id = t.conversation_id)"
            " FROM transcript t JOIN conversations c ON c.id = t.conversation_id"
            f" WHERE t.prefix_hash IN ({marks}) GROUP BY t.conversation_id ORDER BY MIN(c.rowid)",
            prefix_hashes,
        )
        return [PrefixMatch(*row) for row in rows]

    def append(
        self,
        conversation_id: str,
        rows: list[TranscriptRow],
        *,
        branch_of: BranchPoint | None = None,
    ) -> None:
        """Add rows to the end of a conversation's transcript, creating the conversation if
        needed. A new branch starts with its parent's shared messages, from the view its
        branch point names, and with copies of the parent's snapshots up to that view's, so a
        branch of the branch finds them too."""
        view = branch_of.start if branch_of is not None else CompactedView()
        with self._db:
            created = self._db.execute(
                "INSERT OR IGNORE INTO conversations"
                " (id, parent_id, branch_point, summary, compacted_through, core_memory) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    conversation_id,
                    branch_of and branch_of.parent_id,
                    branch_of and branch_of.shared,
                    view.summary,
                    view.through,
                    json.dumps(view.core_memory, ensure_ascii=False),
                ),
            ).rowcount
            if created and branch_of is not None:
                self._db.execute(
                    "INSERT INTO transcript (conversation_id, seq, message, prefix_hash)"
                    " SELECT ?, seq, message, prefix_hash FROM transcript"
                    " WHERE conversation_id = ? AND seq < ? ORDER BY seq",
                    (conversation_id, branch_of.parent_id, branch_of.shared),
                )
                self._db.execute(
                    "INSERT INTO snapshots (conversation_id, created_at, compacted_through, summary, core_memory)"
                    " SELECT ?, created_at, compacted_through, summary, core_memory FROM snapshots"
                    " WHERE conversation_id = ? AND compacted_through <= ? ORDER BY id",
                    (conversation_id, branch_of.parent_id, view.through),
                )
            (start,) = self._db.execute(
                "SELECT COUNT(*) FROM transcript WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            self._db.executemany(
                "INSERT INTO transcript (conversation_id, seq, message, prefix_hash) VALUES (?, ?, ?, ?)",
                [
                    (conversation_id, start + i, json.dumps(message, ensure_ascii=False), prefix_hash)
                    for i, (message, prefix_hash) in enumerate(rows)
                ],
            )

    def compact(self, conversation_id: str, view: CompactedView, *, replacing: CompactedView) -> bool:
        """Give the conversation this view and save a snapshot of it. Refused (False) if another
        compaction already replaced the view this one was computed from."""
        with self._db:
            core_memory = json.dumps(view.core_memory, ensure_ascii=False)
            moved = self._db.execute(
                "UPDATE conversations SET summary = ?, compacted_through = ?, core_memory = ?"
                " WHERE id = ? AND compacted_through = ?",
                (view.summary, view.through, core_memory, conversation_id, replacing.through),
            ).rowcount
            if moved:
                self._db.execute(
                    "INSERT INTO snapshots (conversation_id, compacted_through, summary, core_memory)"
                    " VALUES (?, ?, ?, ?)",
                    (conversation_id, view.through, view.summary, core_memory),
                )
        return bool(moved)

    def latest_snapshot_view(self, conversation_id: str, *, starting_by: int) -> CompactedView:
        """The view of the conversation's latest snapshot whose view starts at or before message
        `starting_by`; uncompacted if there is none."""
        early_enough = [s for s in self.snapshots(conversation_id) if s.compacted_through <= starting_by]
        return early_enough[-1].view if early_enough else CompactedView()

    def snapshots(self, conversation_id: str) -> list[Snapshot]:
        """The conversation's snapshots, oldest first."""
        rows = self._db.execute(
            "SELECT id, created_at, compacted_through, summary, core_memory FROM snapshots"
            " WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
        return [
            Snapshot(id_, created_at, through, summary, _decode_core_memory(core_memory))
            for id_, created_at, through, summary, core_memory in rows
        ]

    def global_memory(self) -> str:
        row = self._db.execute("SELECT text FROM global_memory WHERE id = 1").fetchone()
        return row[0] if row else ""

    def set_global_memory(self, text: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO global_memory (id, text) VALUES (1, ?) ON CONFLICT (id) DO UPDATE SET text = excluded.text",
                (text,),
            )


def _decode_core_memory(stored: str) -> tuple[str, ...]:
    return tuple(json.loads(stored))
