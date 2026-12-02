"""The SQLite store: managed conversations' transcripts, branches, summaries, core memory and
snapshots, the global memory, each transcript message's full-text index row and embedding
(for retrieval), and what the proxy added to messages in the model's view."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import struct
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from localllmax.text import searchable_text

log = logging.getLogger("localllmax.store")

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
-- embedding is the message's embedding as a plain BLOB (float32, little-endian), NULL until
-- the background embedding job reaches it. It is kept even with sqlite-vec loaded, so the
-- vector table can always be rebuilt from it.
CREATE TABLE IF NOT EXISTS transcript (
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    seq INTEGER NOT NULL,
    message TEXT NOT NULL,
    prefix_hash TEXT,
    embedding BLOB,
    PRIMARY KEY (conversation_id, seq)
);
CREATE INDEX IF NOT EXISTS transcript_prefix_hash ON transcript (prefix_hash);
CREATE INDEX IF NOT EXISTS transcript_unembedded ON transcript (conversation_id, seq) WHERE embedding IS NULL;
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
-- A stable key for each transcript message: its rowid in the full-text index (and the vector
-- table). The transcript's own rowids may change on VACUUM. A message gets its key in the same
-- transaction as its index row, so having a key means being indexed.
CREATE TABLE IF NOT EXISTS message_keys (
    id INTEGER PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    UNIQUE (conversation_id, seq),
    FOREIGN KEY (conversation_id, seq) REFERENCES transcript (conversation_id, seq)
);
-- The full-text index over every transcript message, for retrieval.
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(content, thinking);
-- What the proxy added to a transcript message in the model's view (ADR 0006), exactly as the
-- model saw it: the retrieved snippets after a user message's text and the query that found
-- them, or the hidden lookup rounds before a reply (JSON messages). Also the positions (a JSON
-- list) of the messages they brought back, and, for the admin API, each snippet's source and
-- scores and each lookup's query and result (JSON). Kept beside the message, so the
-- transcript stays what was said.
CREATE TABLE IF NOT EXISTS additions (
    conversation_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    text TEXT NOT NULL,
    query TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    snippets TEXT NOT NULL DEFAULT '[]',
    rounds TEXT NOT NULL DEFAULT '[]',
    lookups TEXT NOT NULL DEFAULT '[]',
    seen TEXT NOT NULL DEFAULT 'null',
    PRIMARY KEY (conversation_id, seq),
    FOREIGN KEY (conversation_id, seq) REFERENCES transcript (conversation_id, seq)
);
"""

# nomic-embed-text v1.5, the embeddings upstream's model, gives vectors of this size.
EMBEDDING_DIMENSIONS = 768

# The second copy of each embedding, keyed like the full-text index, when sqlite-vec loads.
_VECTOR_SCHEMA = f"""
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_vec USING vec0(
    embedding float[{EMBEDDING_DIMENSIONS}] distance_metric=cosine
);
"""

# An addition's columns after its key, in Addition's field order: read, written and copied to a
# branch whole.
_ADDITION_COLUMNS = "text, query, sources, snippets, rounds, lookups, seen"
_ADDITION_PLACEHOLDERS = ", ".join("?" * (2 + len(_ADDITION_COLUMNS.split(", "))))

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
    "transcript": {"prefix_hash": "TEXT", "embedding": "BLOB"},
    "snapshots": {"core_memory": "TEXT NOT NULL DEFAULT '[]'"},
    "additions": {
        **{column: "TEXT NOT NULL DEFAULT '[]'" for column in ("sources", "snippets", "rounds", "lookups")},
        "seen": "TEXT NOT NULL DEFAULT 'null'",
    },
}


class SnippetScores(NamedTuple):
    """How retrieval scored the message a snippet came from (the whole message, even when the
    snippet is its thinking): its reciprocal rank fusion score, its rank (from 1) and BM25 score
    in the ranking by words, and its rank in the ranking by meaning, None where that ranking
    didn't have it; and its cosine similarity to the query, whenever both had an embedding."""

    fused: float
    rank_by_words: int | None
    bm25: float | None
    rank_by_meaning: int | None
    similarity: float | None


class RetrievedSnippet(NamedTuple):
    """One retrieved snippet in an addition: the message it came from, the passage as the model
    saw it, and how retrieval scored that message."""

    source: MessageRef
    text: str
    scores: SnippetScores

    def as_json(self) -> dict[str, Any]:
        """As stored, and as the admin API shows it."""
        return {"source": self.source._asdict(), "text": self.text, "scores": self.scores._asdict()}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> RetrievedSnippet:
        return cls(MessageRef(**data["source"]), data["text"], SnippetScores(**data["scores"]))


class Lookup(NamedTuple):
    """One call of the lookup tool: the query the model searched for, the result as the model
    saw it, and the snippets in that result with their sources and scores."""

    query: str
    result: str
    snippets: tuple[RetrievedSnippet, ...]

    def as_json(self) -> dict[str, Any]:
        """As stored, and as the admin API shows it."""
        return {"query": self.query, "result": self.result, "snippets": [s.as_json() for s in self.snippets]}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Lookup:
        return cls(data["query"], data["result"], tuple(RetrievedSnippet.from_json(s) for s in data["snippets"]))


class Addition(NamedTuple):
    """What the proxy added to a message in the model's view, of one of two kinds.

    Retrieved snippets: `text` goes after the message's own text; `query` is what found it, and
    `snippets` each snippet with its source and scores.

    Lookups: `rounds` go before the message, the hidden calls of the lookup tool and their
    results exactly as the model saw them; `lookups` each call's query, result and snippets.
    `seen` is the reply as the model gave it after them, when that differs from the transcript's:
    a streamed reply's earlier rounds' text reached the harness too, so the transcript holds
    every round's, while the model's view holds each round's own.

    Either way, `sources` are the positions of the messages it brought back (in the conversation
    searched). They repeat the snippets' positions, but additions stored before snippets were
    recorded one by one have only the sources, which retrieval still needs."""

    text: str = ""
    query: str = ""
    sources: tuple[int, ...] = ()
    snippets: tuple[RetrievedSnippet, ...] = ()
    rounds: tuple[dict[str, Any], ...] = ()
    lookups: tuple[Lookup, ...] = ()
    seen: dict[str, Any] | None = None

    @property
    def kind(self) -> str:
        return "lookups" if self.rounds else "retrieved_snippets"

    def snippets_json(self) -> list[dict[str, Any]]:
        return [snippet.as_json() for snippet in self.snippets]

    def lookups_json(self) -> list[dict[str, Any]]:
        return [lookup.as_json() for lookup in self.lookups]

    def as_json(self) -> dict[str, Any]:
        """As the admin API shows it."""
        if self.rounds:
            return {"kind": self.kind, "rounds": list(self.rounds), "lookups": self.lookups_json(), "seen": self.seen}
        return {"kind": self.kind, "query": self.query, "text": self.text, "snippets": self.snippets_json()}


class TranscriptRow(NamedTuple):
    message: dict[str, Any]
    # Fingerprints the transcript up to and including this message.
    prefix_hash: str
    addition: Addition | None = None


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
    # How many of its transcript messages are in the full-text index, how many have their
    # embedding, and how many of those are in sqlite-vec's table (None: sqlite-vec didn't load).
    indexed_count: int = 0
    embedded_count: int = 0
    vector_count: int | None = None

    @property
    def view(self) -> CompactedView:
        return CompactedView(self.summary, self.compacted_through, self.core_memory)


class MessageRef(NamedTuple):
    """One transcript message: its conversation and its position there."""

    conversation_id: str
    seq: int


class StoredMessage(NamedTuple):
    ref: MessageRef
    message: dict[str, Any]


@dataclass(frozen=True)
class Corpus:
    """What retrieval may bring back for a turn: the messages of `conversation_id` at positions
    in `among`, which compaction has taken out of the model's view, except those in
    `excluding`: a request pinned in view, and the messages that snippets still in view
    brought back."""

    conversation_id: str
    among: range
    excluding: tuple[int, ...]

    def excluding_also(self, positions: Collection[int]) -> Corpus:
        """The same corpus without the messages at these positions too."""
        return Corpus(self.conversation_id, self.among, tuple(sorted({*self.excluding, *positions})))

    def where(self, keys: str) -> tuple[str, tuple[Any, ...]]:
        """An SQL condition, and its parameters, holding for the message_keys rows (named
        `keys` in the query) of this corpus's messages."""
        skip = ",".join("?" * len(self.excluding))
        return (
            f"{keys}.conversation_id = ? AND {keys}.seq >= ? AND {keys}.seq < ? AND {keys}.seq NOT IN ({skip})",
            (self.conversation_id, self.among.start, self.among.stop, *self.excluding),
        )


class InvalidSearch(ValueError):
    """A full-text query that isn't valid FTS5 syntax."""


class HasBranches(Exception):
    """A conversation can't be deleted while other conversations branch from it."""

    def __init__(self, branches: list[str]) -> None:
        super().__init__(f"branched from by {', '.join(branches)}")
        self.branches = branches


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
        # Without sqlite-vec, embeddings go to the BLOBs only; they fill the table once it loads.
        self.has_vector_table = _load_sqlite_vec(self._db)
        if self.has_vector_table:
            self._db.executescript(_VECTOR_SCHEMA)
        # A store from before the full-text index gets its existing messages indexed now.
        with self._db:
            self._index_unindexed()
            self._fill_vector_table()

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
            " c.core_memory, (SELECT COUNT(*) FROM message_keys k WHERE k.conversation_id = c.id),"
            " (SELECT COUNT(*) FROM transcript t WHERE t.conversation_id = c.id AND t.embedding IS NOT NULL)"
            f" FROM conversations c {where} ORDER BY c.rowid",
            params,
        ).fetchall()
        # One pass over sqlite-vec's table: a lookup per message there is far slower.
        vector_counts: dict[str, int] = (
            dict(
                self._db.execute(
                    "SELECT k.conversation_id, COUNT(*) FROM transcript_vec v JOIN message_keys k ON k.id = v.rowid"
                    " GROUP BY k.conversation_id"
                )
            )
            if self.has_vector_table
            else {}
        )
        return [
            ConversationInfo(
                id_, created_at, parent_id, branch_point, count, summary, through, _decode_core_memory(core_memory),
                indexed_count=indexed,
                embedded_count=embedded,
                vector_count=vector_counts.get(id_, 0) if self.has_vector_table else None,
            )
            for id_, created_at, parent_id, branch_point, count, summary, through, core_memory, indexed, embedded
            in rows
        ]

    def search(self, query: str, *, limit: int) -> list[MessageRef]:
        """The transcript messages matching an FTS5 query, best match first."""
        try:
            rows = self._db.execute(
                "SELECT k.conversation_id, k.seq FROM transcript_fts f JOIN message_keys k ON k.id = f.rowid"
                " WHERE transcript_fts MATCH ? ORDER BY f.rank LIMIT ?",
                (query, limit),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise InvalidSearch(str(exc)) from exc
        return [MessageRef(*row) for row in rows]

    def search_corpus(self, corpus: Corpus, fts_query: str, *, limit: int) -> dict[int, float]:
        """The positions of the corpus's messages that match an FTS5 query, best match first,
        each with its BM25 score (higher is better)."""
        where, params = corpus.where("k")
        try:
            rows = self._db.execute(
                "SELECT k.seq, -f.rank FROM transcript_fts f JOIN message_keys k ON k.id = f.rowid"
                f" WHERE transcript_fts MATCH ? AND {where} ORDER BY f.rank LIMIT ?",
                (fts_query, *params, limit),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise InvalidSearch(str(exc)) from exc
        return dict(rows)

    def similarities(self, corpus: Corpus, embedding: Sequence[float]) -> dict[int, float]:
        """The cosine similarity to `embedding` of each of the corpus's messages that has an
        embedding, by position: computed by sqlite-vec when it loaded, from the BLOBs otherwise."""
        where, params = corpus.where("k")
        if self.has_vector_table:
            # CROSS JOIN keeps the keys first, so each embedding is looked up by its key rather
            # than the whole vector table scanned.
            rows = self._db.execute(
                "SELECT k.seq, 1 - vec_distance_cosine(v.embedding, ?) FROM message_keys k"
                f" CROSS JOIN transcript_vec v ON v.rowid = k.id WHERE {where}",
                (_blob(embedding), *params),
            )
            return dict(rows)
        rows = self._db.execute(
            "SELECT k.seq, t.embedding FROM message_keys k"
            " JOIN transcript t ON t.conversation_id = k.conversation_id AND t.seq = k.seq"
            f" WHERE t.embedding IS NOT NULL AND {where}",
            params,
        )
        return {seq: _cosine(embedding, struct.unpack(f"<{len(blob) // 4}f", blob)) for seq, blob in rows}

    def messages_at(self, conversation_id: str, positions: Collection[int]) -> dict[int, dict[str, Any]]:
        """The conversation's transcript messages at these positions, by position."""
        rows = self._db.execute(
            "SELECT seq, message FROM transcript WHERE conversation_id = ?"
            f" AND seq IN ({','.join('?' * len(positions))})",
            (conversation_id, *positions),
        )
        return {seq: json.loads(message) for seq, message in rows}

    def additions(self, conversation_id: str) -> dict[int, Addition]:
        """What the proxy added to the conversation's messages, by position."""
        rows = self._db.execute(
            f"SELECT seq, {_ADDITION_COLUMNS} FROM additions WHERE conversation_id = ?", (conversation_id,)
        )
        return {
            seq: Addition(
                text,
                query,
                tuple(json.loads(sources)),
                tuple(RetrievedSnippet.from_json(s) for s in json.loads(snippets)),
                tuple(json.loads(rounds)),
                tuple(Lookup.from_json(lookup) for lookup in json.loads(lookups)),
                json.loads(seen),
            )
            for seq, text, query, sources, snippets, rounds, lookups, seen in rows
        }

    def shared_additions(self, branch_of: BranchPoint) -> dict[int, Addition]:
        """The parent's additions on the messages a branch shares with it, which the branch's
        copies carry (the store copies them when it creates the branch)."""
        return {seq: addition for seq, addition in self.additions(branch_of.parent_id).items() if seq < branch_of.shared}

    def unembedded(self, *, limit: int, after: MessageRef | None = None) -> list[StoredMessage]:
        """Up to `limit` transcript messages that have no embedding yet, in conversation and
        position order, starting after `after` (so a pass can move past one it couldn't embed)."""
        start = after or MessageRef("", -1)
        rows = self._db.execute(
            "SELECT conversation_id, seq, message FROM transcript"
            " WHERE embedding IS NULL AND (conversation_id, seq) > (?, ?) ORDER BY conversation_id, seq LIMIT ?",
            (*start, limit),
        )
        return [StoredMessage(MessageRef(owner, seq), json.loads(message)) for owner, seq, message in rows]

    def set_embeddings(self, embeddings: dict[MessageRef, list[float]]) -> None:
        """Store messages' embeddings, in one transaction (one per message would cost a disk
        sync each): as their BLOBs, and in sqlite-vec's table when it loaded."""
        with self._db:
            for ref, embedding in embeddings.items():
                if len(embedding) != EMBEDDING_DIMENSIONS:
                    raise ValueError(f"an embedding has {EMBEDDING_DIMENSIONS} dimensions, not {len(embedding)}")
                blob = _blob(embedding)
                stored = self._db.execute(
                    "UPDATE transcript SET embedding = ? WHERE conversation_id = ? AND seq = ? AND embedding IS NULL",
                    (blob, *ref),
                ).rowcount
                if stored:
                    (key,) = self._db.execute(
                        "SELECT id FROM message_keys WHERE conversation_id = ? AND seq = ?", ref
                    ).fetchone()
                    self._add_to_vector_table([(key, blob)])

    def _add_to_vector_table(self, rows: list[tuple[int, bytes]]) -> None:
        """Copy (message key, embedding BLOB) rows into sqlite-vec's table, if it loaded."""
        if self.has_vector_table:
            self._db.executemany("INSERT INTO transcript_vec (rowid, embedding) VALUES (?, ?)", rows)

    def _index_unindexed(self, conversation_id: str | None = None) -> None:
        """Put the transcript messages that aren't in the full-text index yet (of one
        conversation, or of every one) into it, and into sqlite-vec's table those that already
        have their embedding (a branch's copies of its parent's messages bring theirs along).
        Call inside a transaction."""
        where = "" if conversation_id is None else "AND t.conversation_id = ?"
        rows = self._db.execute(
            "SELECT t.conversation_id, t.seq, t.message, t.embedding FROM transcript t WHERE NOT EXISTS"
            " (SELECT 1 FROM message_keys k WHERE k.conversation_id = t.conversation_id AND k.seq = t.seq)"
            f" {where} ORDER BY t.rowid",
            () if conversation_id is None else (conversation_id,),
        ).fetchall()
        for owner, seq, message, embedding in rows:
            (key,) = self._db.execute(
                "INSERT INTO message_keys (conversation_id, seq) VALUES (?, ?) RETURNING id", (owner, seq)
            ).fetchone()
            content, thinking = searchable_text(json.loads(message))
            self._db.execute(
                "INSERT INTO transcript_fts (rowid, content, thinking) VALUES (?, ?, ?)", (key, content, thinking)
            )
            if embedding is not None:
                self._add_to_vector_table([(key, embedding)])

    def _fill_vector_table(self) -> None:
        """Copy into sqlite-vec's table every embedding BLOB it lacks: those stored while
        sqlite-vec couldn't load. Call inside a transaction."""
        if not self.has_vector_table:
            return
        # One pass over the table, as in _conversation_rows.
        present = {rowid for (rowid,) in self._db.execute("SELECT rowid FROM transcript_vec")}
        missing = [
            (key, embedding)
            for key, embedding in self._db.execute(
                "SELECT k.id, t.embedding FROM transcript t"
                " JOIN message_keys k ON k.conversation_id = t.conversation_id AND k.seq = t.seq"
                " WHERE t.embedding IS NOT NULL"
            )
            if key not in present
        ]
        self._add_to_vector_table(missing)
        if missing:
            log.info("filled sqlite-vec's table with %d stored embeddings", len(missing))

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
        needed. A new branch starts with its parent's shared messages and their additions, from
        the view its branch point names, and with copies of the parent's snapshots up to that
        view's, so a branch of the branch finds them too."""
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
                    "INSERT INTO transcript (conversation_id, seq, message, prefix_hash, embedding)"
                    " SELECT ?, seq, message, prefix_hash, embedding FROM transcript"
                    " WHERE conversation_id = ? AND seq < ? ORDER BY seq",
                    (conversation_id, branch_of.parent_id, branch_of.shared),
                )
                # The additions shared_additions reads for the branch's first turn, copied whole.
                self._db.execute(
                    f"INSERT INTO additions (conversation_id, seq, {_ADDITION_COLUMNS})"
                    f" SELECT ?, seq, {_ADDITION_COLUMNS} FROM additions"
                    " WHERE conversation_id = ? AND seq < ?",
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
                    for i, (message, prefix_hash, _) in enumerate(rows)
                ],
            )
            self._db.executemany(
                f"INSERT INTO additions (conversation_id, seq, {_ADDITION_COLUMNS}) VALUES ({_ADDITION_PLACEHOLDERS})",
                [
                    (
                        conversation_id,
                        start + i,
                        row.addition.text,
                        row.addition.query,
                        json.dumps(row.addition.sources),
                        json.dumps(row.addition.snippets_json(), ensure_ascii=False),
                        json.dumps(row.addition.rounds, ensure_ascii=False),
                        json.dumps(row.addition.lookups_json(), ensure_ascii=False),
                        json.dumps(row.addition.seen, ensure_ascii=False),
                    )
                    for i, row in enumerate(rows)
                    if row.addition is not None
                ],
            )
            # The new messages, and a new branch's copies of its parent's, join the index.
            self._index_unindexed(conversation_id)

    def delete(self, conversation_id: str) -> int:
        """Delete the conversation and everything stored for it: its transcript, the messages'
        full-text index rows, embeddings and additions, and its snapshots. Returns how many transcript
        messages went. A conversation that others branch from is refused (HasBranches): they
        name it as their parent."""
        with self._db:
            branches = [
                id_ for (id_,) in self._db.execute(
                    "SELECT id FROM conversations WHERE parent_id = ? ORDER BY rowid", (conversation_id,)
                )
            ]
            if branches:
                raise HasBranches(branches)
            keys = [
                (key,)
                for (key,) in self._db.execute(
                    "SELECT id FROM message_keys WHERE conversation_id = ?", (conversation_id,)
                )
            ]
            self._db.executemany("DELETE FROM transcript_fts WHERE rowid = ?", keys)
            if self.has_vector_table:
                self._db.executemany("DELETE FROM transcript_vec WHERE rowid = ?", keys)
            self._db.execute("DELETE FROM message_keys WHERE conversation_id = ?", (conversation_id,))
            self._db.execute("DELETE FROM additions WHERE conversation_id = ?", (conversation_id,))
            messages = self._db.execute("DELETE FROM transcript WHERE conversation_id = ?", (conversation_id,)).rowcount
            self._db.execute("DELETE FROM snapshots WHERE conversation_id = ?", (conversation_id,))
            self._db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return messages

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


def _blob(vector: Sequence[float]) -> bytes:
    """A vector as stored: float32, little-endian (sqlite-vec reads the same layout)."""
    return struct.pack(f"<{len(vector)}f", *vector)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norms if norms else 0.0


def _load_sqlite_vec(db: sqlite3.Connection) -> bool:
    """Load the sqlite-vec extension into the connection; False (logged) if it can't be."""
    try:
        import sqlite_vec

        db.enable_load_extension(True)
        try:
            sqlite_vec.load(db)
        finally:
            db.enable_load_extension(False)
    except (ImportError, AttributeError, sqlite3.Error) as exc:
        # AttributeError: a Python whose sqlite3 was built without extension loading.
        log.warning(
            "sqlite-vec could not be loaded (%r): embeddings are stored as BLOBs only, and fill its table"
            " once it loads",
            exc,
        )
        return False
    return True
