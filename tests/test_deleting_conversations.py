"""The admin API deletes a managed conversation and everything stored for it."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import sys
from pathlib import Path

import httpx
import pytest
import sqlite_vec

from tests.compacting import SUMMARY, converse, fold_reply, snapshots, wait_for_background
from tests.conftest import COMPACTING_CONFIG, EMBEDDINGS_UPSTREAM, make_proxy, upstreams
from tests.conversations import (
    ASK,
    SYSTEM,
    completion,
    contents,
    conversation_details,
    conversation_of,
    reply,
    send,
    user,
)
from tests.fakes import FakeLlamaServer

CONFIG = COMPACTING_CONFIG + EMBEDDINGS_UPSTREAM
OTHER = [{"role": "system", "content": "You name things."}, user("Name a sorting algorithm?")]


def stored_rows(tmp_path: Path) -> dict[str, int]:
    """How many rows each of the store's tables holds, read from the file itself: rows a delete
    left behind would belong to no conversation, so the admin API can't show them."""
    tables = ["conversations", "transcript", "message_keys", "snapshots", "transcript_fts", "transcript_vec"]
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "localllmax.db")) as db:
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        return {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in tables}


async def held_by(proxy: httpx.AsyncClient, conversation_id: str) -> dict[str, int]:
    """What the admin API says is stored for one conversation, as stored_rows counts it."""
    details = await conversation_details(proxy, conversation_id)
    return {
        "conversations": 1,
        "transcript": details["message_count"],
        "message_keys": details["indexed_count"],
        "snapshots": len(await snapshots(proxy, conversation_id)),
        "transcript_fts": details["indexed_count"],
        "transcript_vec": details["vector_count"],
    }


async def test_deleting_a_conversation_removes_everything_stored_for_it_and_nothing_else(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply())
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=CONFIG) as proxy:
        # Compacted (so it has a snapshot), indexed and embedded.
        doomed = await converse(proxy, engine, range(1, 5))
        engine.reply_json(completion("Quicksort.", "A classic."))
        kept = conversation_of(await send(proxy, None, OTHER))
        await wait_for_background(proxy)
        assert (await conversation_details(proxy, doomed))["summary"] == SUMMARY
        kept_before = await held_by(proxy, kept)

        response = await proxy.delete(f"/admin/conversations/{doomed}")

        assert response.status_code == 200
        assert response.json() == {"deleted": doomed, "messages": 9}
        assert (await proxy.get(f"/admin/conversations/{doomed}")).status_code == 404
        listed = (await proxy.get("/admin/conversations")).json()["conversations"]
        assert [c["id"] for c in listed] == [kept]
        assert (await proxy.get("/admin/search", params={"q": "storage"})).json()["matches"] == []
        assert await held_by(proxy, kept) == kept_before

    assert stored_rows(tmp_path) == kept_before


async def test_deleting_an_unknown_conversation_is_refused(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    async with make_proxy(tmp_path, upstreams(engine, worker), config=CONFIG) as proxy:
        response = await proxy.delete("/admin/conversations/c-nope")

    assert response.status_code == 404
    assert "c-nope" in response.json()["error"]


async def test_without_sqlite_vec_a_deleted_conversation_s_embeddings_go_with_it(
    tmp_path: Path,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    embeddings: FakeLlamaServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker.reply_json(fold_reply())
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=CONFIG) as proxy:
        doomed = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        assert (await conversation_details(proxy, doomed))["embedded_count"] == 9

        assert (await proxy.delete(f"/admin/conversations/{doomed}")).status_code == 200

    # Once sqlite-vec loads, its table is filled from the stored BLOBs: none are left to fill it.
    monkeypatch.undo()
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=CONFIG) as proxy:
        assert (await proxy.get("/admin/conversations")).json()["conversations"] == []
    assert set(stored_rows(tmp_path).values()) == {0}


async def test_a_conversation_deleted_while_it_is_compacted_and_embedded_stays_deleted(
    tmp_path: Path,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    embeddings: FakeLlamaServer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker.reply_json(fold_reply(), delay=0.3)
    embeddings.embeddings_delay = 0.3
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=CONFIG) as proxy:
        doomed = await converse(proxy, engine, range(1, 5))
        # The background work after the last turn is under way: the worker is folding and the
        # embeddings upstream embedding.
        while not (worker.requests and embeddings.embedding_requests):
            await asyncio.sleep(0.01)

        # The delete waits for that work, then takes its results too.
        assert (await proxy.delete(f"/admin/conversations/{doomed}")).status_code == 200
        await wait_for_background(proxy)

        assert (await proxy.get(f"/admin/conversations/{doomed}")).status_code == 404
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith("localllmax")]
    assert set(stored_rows(tmp_path).values()) == {0}


async def test_a_new_conversation_given_a_deleted_one_s_id_gets_nothing_of_the_old_one(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(), delay=0.3)
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=CONFIG) as proxy:
        doomed = await converse(proxy, engine, range(1, 5))
        while not worker.requests:
            await asyncio.sleep(0.01)

        assert (await proxy.delete(f"/admin/conversations/{doomed}")).status_code == 200
        # A harness names a new conversation with the same id, as X-Conversation-Id lets it.
        engine.reply_json(completion("Hello.", "A greeting."))
        assert conversation_of(await send(proxy, doomed, [SYSTEM, user("Start over?")])) == doomed
        await wait_for_background(proxy)

        # The old conversation's compaction finished before the delete, not into the new one.
        details = await conversation_details(proxy, doomed)
        assert (details["summary"], details["message_count"]) == ("", 3)
        assert await snapshots(proxy, doomed) == []


@pytest.mark.parametrize(
    "follow_up",
    [
        pytest.param([SYSTEM, ASK, reply("SQLite."), user("Schema?")], id="continuing it"),
        # Regenerating the reply branches the conversation, from a parent that is then gone.
        pytest.param([SYSTEM, ASK], id="branching from it"),
    ],
)
async def test_a_turn_that_ends_after_its_conversation_was_deleted_does_not_bring_it_back(
    managed: httpx.AsyncClient,
    engine: FakeLlamaServer,
    caplog: pytest.LogCaptureFixture,
    follow_up: list[dict[str, str]],
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("Two tables.", "Keep it small."), delay=0.3)
    conversation = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    turn = asyncio.create_task(send(managed, None, follow_up))
    while len(engine.requests) < 2:
        await asyncio.sleep(0.01)

    deleted = await managed.delete(f"/admin/conversations/{conversation}")

    # The delete doesn't wait for the turn generating, and the turn's reply still reaches the
    # harness, but it isn't recorded: that would bring the conversation back holding only it.
    assert deleted.json() == {"deleted": conversation, "messages": 3}
    assert not turn.done()
    assert (await turn).status_code == 200
    assert (await managed.get("/admin/conversations")).json()["conversations"] == []
    assert any(f"conversation {conversation} was deleted during this turn" in r.getMessage() for r in caplog.records)


async def test_a_conversation_with_branches_is_kept_until_its_branches_are_deleted(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("DuckDB.", "Analytics."))
    parent = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    # Regenerating the reply branches the conversation.
    branch = conversation_of(await send(managed, None, [SYSTEM, ASK]))

    refused = await managed.delete(f"/admin/conversations/{parent}")

    assert refused.status_code == 409
    assert branch in refused.json()["error"]
    assert await contents(managed, parent) == [SYSTEM["content"], ASK["content"], "SQLite."]

    assert (await managed.delete(f"/admin/conversations/{branch}")).status_code == 200
    assert (await managed.delete(f"/admin/conversations/{parent}")).status_code == 200
    assert (await managed.get("/admin/conversations")).json()["conversations"] == []
