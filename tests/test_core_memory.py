"""Core memory: durable facts from compacted turns, kept up to date by the worker at each compaction."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from tests.compacting import (
    SUMMARY,
    add,
    converse,
    delete,
    fold_reply,
    question,
    snapshots,
    update,
    wait_for_background,
)
from tests.conftest import COMPACTING_CONFIG, make_proxy, upstreams
from tests.conversations import SYSTEM, conversation_details
from tests.fakes import FakeLlamaServer

SQLITE = "The CLI stores its data in SQLite."
POSTGRES = "The CLI stores its data in Postgres, not SQLite."
NAME = "The CLI is called stowaway."


@pytest.fixture
def proxy(compacting: httpx.AsyncClient) -> httpx.AsyncClient:
    return compacting


async def core_memory(proxy: httpx.AsyncClient, conversation_id: str) -> list[str]:
    facts: list[str] = (await conversation_details(proxy, conversation_id))["core_memory"]
    return facts


async def compact_twice(proxy: httpx.AsyncClient, engine: FakeLlamaServer) -> str:
    """Six turns of one conversation, compacted after the fourth and again after the sixth."""
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)
    await converse(proxy, engine, range(5, 7))
    await wait_for_background(proxy)
    return conversation


async def test_a_fact_from_a_compacted_turn_is_in_core_memory_and_the_next_prompt(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE), add(NAME)))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    await converse(proxy, engine, range(5, 6))

    assert await core_memory(proxy, conversation) == [SQLITE, NAME]
    assert f"## Facts from this conversation\n\n- {SQLITE}\n- {NAME}" in engine.requests[-1]["messages"][0]["content"]


async def test_core_memory_sits_after_the_global_memory_and_before_the_summary(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    await proxy.put("/admin/global-memory", json={"text": "The user writes Python."})
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE)))
    await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    await converse(proxy, engine, range(5, 6))

    assert engine.requests[-1]["messages"][0]["content"] == (
        f"{SYSTEM['content']}\n\n"
        "## About the user\n\nThe user writes Python.\n\n"
        f"## Facts from this conversation\n\n- {SQLITE}\n\n"
        f"## Earlier in this conversation\n\n{SUMMARY}"
    )


async def test_a_changed_fact_is_updated_at_the_next_compaction_not_added_again(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE), add(NAME)))
    worker.reply_json(fold_reply(SUMMARY, update(1, POSTGRES)))

    conversation = await compact_twice(proxy, engine)

    # The worker saw the facts so far, numbered, so it could name the one to update.
    assert f"1. {SQLITE}\n2. {NAME}" in worker.requests[1]["messages"][-1]["content"]
    assert await core_memory(proxy, conversation) == [POSTGRES, NAME]


async def test_a_retracted_fact_is_deleted_at_the_next_compaction(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE), add(NAME)))
    worker.reply_json(fold_reply(SUMMARY, delete(1)))

    conversation = await compact_twice(proxy, engine)
    await converse(proxy, engine, range(7, 8))

    assert await core_memory(proxy, conversation) == [NAME]
    assert SQLITE not in engine.requests[-1]["messages"][0]["content"]


async def test_core_memory_changes_only_at_compaction(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE)))
    await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    await converse(proxy, engine, range(5, 6))  # not past the trigger: no compaction

    prompts = [sent["messages"] for sent in engine.requests]
    assert SQLITE not in prompts[3][0]["content"]
    assert SQLITE in prompts[4][0]["content"]
    assert len(worker.requests) == 1


async def test_each_snapshot_keeps_core_memory_as_it_stood_after_that_compaction(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE), add(NAME)))
    worker.reply_json(fold_reply(SUMMARY, update(1, POSTGRES)))

    conversation = await compact_twice(proxy, engine)

    assert [s["core_memory"] for s in await snapshots(proxy, conversation)] == [[SQLITE, NAME], [POSTGRES, NAME]]


async def test_a_fact_both_deleted_and_updated_in_one_compaction_is_replaced(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # The real worker often says "delete 1, update 1" when it means "replace 1".
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE), add(NAME)))
    worker.reply_json(fold_reply(SUMMARY, delete(1), update(1, POSTGRES)))

    conversation = await compact_twice(proxy, engine)

    assert await core_memory(proxy, conversation) == [POSTGRES, NAME]


async def test_an_update_naming_no_fact_adds_it_and_a_delete_naming_none_is_ignored(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE)))
    worker.reply_json(fold_reply(SUMMARY, update(7, NAME), delete(9)))

    conversation = await compact_twice(proxy, engine)

    assert await core_memory(proxy, conversation) == [SQLITE, NAME]


async def test_facts_found_in_one_pass_are_shown_to_the_next(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply("First pass.", add(SQLITE)))
    worker.reply_json(fold_reply(SUMMARY, update(1, POSTGRES)))
    config = COMPACTING_CONFIG + "compaction_fold_chars = 150\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        facts = await core_memory(proxy, conversation)

    first, second = (request["messages"][-1]["content"] for request in worker.requests)
    assert question(1)["content"] in first and f"1. {SQLITE}" in second
    assert facts == [POSTGRES]
