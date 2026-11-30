"""Storage prep for v2 retrieval: every transcript message is full-text indexed and embedded."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.compacting import SUMMARY, converse, fold_reply, wait_for_background
from tests.conftest import COMPACTING_CONFIG, EMBEDDING_CONFIG, EMBEDDINGS_UPSTREAM, make_proxy, upstreams
from tests.conversations import (
    ASK,
    SYSTEM,
    completion,
    conversation_details,
    conversation_of,
    reply,
    send,
    user,
)
from tests.fakes import FakeLlamaServer


async def search(proxy: httpx.AsyncClient, query: str) -> list[dict[str, Any]]:
    response = await proxy.get("/admin/search", params={"q": query})
    assert response.status_code == 200, response.text
    matches: list[dict[str, Any]] = response.json()["matches"]
    return matches


async def test_recorded_messages_and_their_thinking_are_in_the_full_text_index(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Use SQLite.", "A single file keeps backups trivial."))

    conversation = conversation_of(await send(managed, None, [SYSTEM, ASK]))

    assert await search(managed, "database") == [{"conversation_id": conversation, "seq": 1}]
    assert await search(managed, "backups") == [{"conversation_id": conversation, "seq": 2}]
    assert (await conversation_details(managed, conversation))["indexed_count"] == 3


async def test_a_branch_s_copies_of_its_parent_s_messages_are_in_the_full_text_index(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Use SQLite.", "One file."))
    engine.reply_json(completion("Two tables.", "Keep it small."))
    engine.reply_json(completion("An index on seq.", "Lookups by position."))
    parent = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    await send(managed, None, [SYSTEM, ASK, reply("Use SQLite."), user("Schema?")])

    branch = conversation_of(await send(managed, None, [SYSTEM, ASK, reply("Use SQLite."), user("Indexes?")]))

    assert branch != parent
    found = await search(managed, "database")
    assert sorted(m["conversation_id"] for m in found) == sorted([parent, branch])
    assert (await conversation_details(managed, branch))["indexed_count"] == 5


async def test_an_invalid_full_text_query_is_refused(managed: httpx.AsyncClient) -> None:
    response = await managed.get("/admin/search", params={"q": '"unclosed'})

    assert response.status_code == 400
    assert "Invalid full-text query" in response.json()["error"]


async def test_every_transcript_message_is_embedded_as_a_document_in_the_background_after_the_reply(
    embedding_proxy: httpx.AsyncClient, engine: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Use SQLite.", "One file."))

    conversation = conversation_of(await send(embedding_proxy, None, [SYSTEM, ASK]))
    await wait_for_background(embedding_proxy)

    details = await conversation_details(embedding_proxy, conversation)
    assert (details["embedded_count"], details["vector_count"]) == (3, 3)
    assert embeddings.embedded_inputs == [
        f"search_document: {SYSTEM['content']}",
        f"search_document: {ASK['content']}",
        "search_document: Use SQLite.",
    ]


async def test_messages_the_embeddings_upstream_missed_while_down_are_embedded_after_a_later_turn(
    embedding_proxy: httpx.AsyncClient, engine: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Use SQLite.", "One file."))
    engine.reply_json(completion("Two tables.", "Keep it small."))
    embeddings.embeddings_status = 503

    first = await send(embedding_proxy, None, [SYSTEM, ASK])
    await wait_for_background(embedding_proxy)
    conversation = conversation_of(first)
    assert (await conversation_details(embedding_proxy, conversation))["embedded_count"] == 0

    embeddings.embeddings_status = 200
    await send(embedding_proxy, conversation, [SYSTEM, ASK, reply("Use SQLite."), user("Schema?")])
    await wait_for_background(embedding_proxy)

    assert (await conversation_details(embedding_proxy, conversation))["embedded_count"] == 5


async def test_turns_succeed_without_an_embeddings_upstream(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Use SQLite.", "One file."))

    conversation = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    await wait_for_background(managed)

    details = await conversation_details(managed, conversation)
    assert (details["indexed_count"], details["embedded_count"]) == (3, 0)


async def test_turns_succeed_while_the_embeddings_upstream_is_not_running(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Use SQLite.", "One file."))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=EMBEDDING_CONFIG) as proxy:
        conversation = conversation_of(await send(proxy, None, [SYSTEM, ASK]))
        await wait_for_background(proxy)

        assert (await conversation_details(proxy, conversation))["embedded_count"] == 0


async def test_without_sqlite_vec_embeddings_go_to_their_blobs_and_fill_its_table_once_it_loads(
    tmp_path: Path,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    embeddings: FakeLlamaServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = COMPACTING_CONFIG + EMBEDDINGS_UPSTREAM
    worker.reply_json(fold_reply())
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=config) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)

        details = await conversation_details(proxy, conversation)
        assert details["summary"] == SUMMARY
        assert (details["embedded_count"], details["vector_count"]) == (9, None)

    monkeypatch.undo()
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=config) as proxy:
        details = await conversation_details(proxy, conversation)
        assert (details["embedded_count"], details["vector_count"]) == (9, 9)


OLD_CONVERSATION = {"old": [SYSTEM, ASK, reply("Use SQLite.")]}


def write_store_from_before_retrieval(
    tmp_path: Path, conversations: dict[str, list[dict[str, Any]]] = OLD_CONVERSATION
) -> None:
    """The proxy's store file as written before full-text indexing and embeddings existed,
    holding these conversations (by default "old": the system prompt, ASK and one reply)."""
    (tmp_path / "data").mkdir()
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "localllmax.db")) as db, db:
        db.executescript(
            "CREATE TABLE conversations (id TEXT PRIMARY KEY, created_at TEXT NOT NULL DEFAULT (datetime('now')));"
            "CREATE TABLE transcript (conversation_id TEXT NOT NULL REFERENCES conversations(id),"
            " seq INTEGER NOT NULL, message TEXT NOT NULL, PRIMARY KEY (conversation_id, seq));"
        )
        db.executemany("INSERT INTO conversations (id) VALUES (?)", [(id_,) for id_ in conversations])
        db.executemany(
            "INSERT INTO transcript (conversation_id, seq, message) VALUES (?, ?, ?)",
            [(id_, seq, json.dumps(m)) for id_, messages in conversations.items() for seq, m in enumerate(messages)],
        )


async def test_an_existing_store_s_messages_are_embedded_at_startup(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    write_store_from_before_retrieval(tmp_path)

    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=EMBEDDING_CONFIG) as proxy:
        await wait_for_background(proxy)

        details = await conversation_details(proxy, "old")
        assert (details["embedded_count"], details["vector_count"]) == (3, 3)


async def test_an_existing_store_s_messages_are_indexed_at_startup_and_embedded_after_a_turn(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    write_store_from_before_retrieval(tmp_path)
    engine.reply_json(completion("Two tables.", "Keep it small."))

    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=EMBEDDING_CONFIG) as proxy:
        assert await search(proxy, "database") == [{"conversation_id": "old", "seq": 1}]
        assert (await conversation_details(proxy, "old"))["indexed_count"] == 3

        await send(proxy, "old", [SYSTEM, ASK, reply("Use SQLite."), user("Schema?")])
        await wait_for_background(proxy)

        details = await conversation_details(proxy, "old")
        assert (details["indexed_count"], details["embedded_count"], details["vector_count"]) == (5, 5, 5)


async def test_a_message_longer_than_the_embedding_context_is_embedded_in_chunks_as_one_embedding(
    embedding_proxy: httpx.AsyncClient, engine: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    pasted = " ".join(f"line{i}" for i in range(1000))  # 7,889 characters
    engine.reply_json(completion("Use SQLite.", "One file."))

    conversation = conversation_of(await send(embedding_proxy, None, [SYSTEM, user(pasted)]))
    await wait_for_background(embedding_proxy)

    chunks = [text.removeprefix("search_document: ") for text in embeddings.embedded_inputs[1:-1]]
    assert len(chunks) == 4
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert " ".join(chunks) == pasted
    assert (await conversation_details(embedding_proxy, conversation))["embedded_count"] == 3


async def test_a_message_the_embeddings_upstream_refuses_does_not_hold_up_the_others(
    embedding_proxy: httpx.AsyncClient, engine: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Use SQLite.", "One file."))
    engine.reply_json(completion("Two tables.", "Keep it small."))
    embeddings.refused_text = "UNEMBEDDABLE"
    history = [SYSTEM, user("UNEMBEDDABLE paste"), reply("Use SQLite.")]

    conversation = conversation_of(await send(embedding_proxy, None, history[:2]))
    await wait_for_background(embedding_proxy)
    assert (await conversation_details(embedding_proxy, conversation))["embedded_count"] == 2

    await send(embedding_proxy, conversation, [*history, user("Schema?")])
    await wait_for_background(embedding_proxy)

    assert (await conversation_details(embedding_proxy, conversation))["embedded_count"] == 4


async def test_startup_and_the_conversation_list_stay_fast_with_thousands_of_embedded_messages(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    # Fakes hold a few messages per conversation; costs that grow per message only show here.
    # A lookup per message in sqlite-vec's table took about 1.4 s for this store; the budget
    # leaves CI room while catching that.
    budget_seconds = 0.5
    conversations = {f"c{n}": [SYSTEM, *(user(f"Question {n}.{k}?") for k in range(99))] for n in range(30)}
    write_store_from_before_retrieval(tmp_path, conversations)
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=EMBEDDING_CONFIG) as proxy:
        await wait_for_background(proxy)

    started = time.perf_counter()
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=EMBEDDING_CONFIG) as proxy:
        startup = time.perf_counter() - started
        started = time.perf_counter()
        listed = (await proxy.get("/admin/conversations")).json()["conversations"]
        listing = time.perf_counter() - started

    assert sum(c["vector_count"] for c in listed) == 3000
    assert startup < budget_seconds, f"startup took {startup:.2f} s"
    assert listing < budget_seconds, f"listing conversations took {listing:.2f} s"
