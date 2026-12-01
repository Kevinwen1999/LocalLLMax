"""Core memory: durable facts from compacted turns, kept up to date by the worker at each compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.compacting import (
    SUMMARY,
    add,
    compact_twice,
    consolidate_reply,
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


async def test_a_change_naming_no_fact_is_ignored(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # Adding the fact instead could contradict the one the worker meant; the summary still has it.
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE)))
    worker.reply_json(fold_reply(SUMMARY, update(7, POSTGRES), delete(9), add(NAME)))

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


CAPPED_CONFIG = COMPACTING_CONFIG + "core_memory_max_facts = 3\ncore_memory_target_facts = 2\n"
FACTS = [f"Fact {k} about the storage layer." for k in range(1, 5)]


async def test_core_memory_past_its_cap_is_consolidated_by_the_worker(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, *map(add, FACTS)))  # 4 facts, past the cap of 3
    worker.reply_json(consolidate_reply(FACTS[0], "Facts 2 to 4 cover the rest of the storage layer."))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=CAPPED_CONFIG) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        facts = await core_memory(proxy, conversation)

    assert facts == [FACTS[0], "Facts 2 to 4 cover the rest of the storage layer."]
    consolidate = worker.requests[1]
    assert all(fact in consolidate["messages"][-1]["content"] for fact in FACTS)
    assert "at most 2 facts" in consolidate["messages"][0]["content"]


WIDE_CAP_CONFIG = COMPACTING_CONFIG + "core_memory_max_facts = 10\ncore_memory_target_facts = 4\n"
MANY_FACTS = [f"Fact {k} about the storage layer." for k in range(1, 13)]


async def consolidated(tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, *kept: str) -> dict[str, Any]:
    """The conversation after a fold adds 12 facts (past the cap of 10) and the worker merges
    them into `kept`, each time it is asked."""
    for _ in range(2):
        worker.reply_json(fold_reply(SUMMARY, *map(add, MANY_FACTS)))
        for _ in range(3):
            worker.reply_json(consolidate_reply(*kept))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=WIDE_CAP_CONFIG) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        return await conversation_details(proxy, conversation)


async def test_a_core_memory_merged_down_to_its_target_is_kept_however_many_facts_it_had(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    details = await consolidated(tmp_path, engine, worker, *MANY_FACTS[:4])  # 12 facts merged into 4

    assert (details["summary"], details["core_memory"]) == (SUMMARY, MANY_FACTS[:4])


async def test_a_consolidation_that_stops_short_of_the_target_but_within_the_cap_is_kept(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    details = await consolidated(tmp_path, engine, worker, *MANY_FACTS[:10])  # asked for 4, cap of 10

    assert (details["summary"], details["core_memory"]) == (SUMMARY, MANY_FACTS[:10])


async def test_a_consolidation_handed_back_past_the_cap_is_asked_for_again(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, *map(add, MANY_FACTS)))
    worker.reply_json(consolidate_reply(*MANY_FACTS))  # unshortened, as the real worker sometimes does
    worker.reply_json(consolidate_reply(*MANY_FACTS[:4]))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=WIDE_CAP_CONFIG) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        facts = await core_memory(proxy, conversation)

    assert facts == MANY_FACTS[:4]


async def test_a_core_memory_the_worker_cannot_bring_within_its_cap_counts_as_a_failed_fold(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    details = await consolidated(tmp_path, engine, worker, *MANY_FACTS[:11])

    assert (details["summary"], details["core_memory"], details["compacted_through"]) == ("", [], 5)
    assert len(worker.requests) == 8


async def test_a_consolidation_that_would_wipe_core_memory_counts_as_a_failed_fold(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    details = await consolidated(tmp_path, engine, worker, MANY_FACTS[0])  # 1 left, under half the target of 4

    assert (details["summary"], details["core_memory"], details["compacted_through"]) == ("", [], 5)
    assert len(worker.requests) == 8


async def test_a_fold_that_deletes_most_of_core_memory_a_little_per_pass_is_rejected(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # Each question and answer is a pass of its own; the second compaction folds three turns.
    config = COMPACTING_CONFIG + "compaction_fold_chars = 150\n"
    worker.reply_json(fold_reply(SUMMARY, *map(add, FACTS)))
    worker.reply_json(fold_reply(SUMMARY))
    for _ in range(2):
        worker.reply_json(fold_reply(SUMMARY + " Later.", delete(1)))  # 1 of 4
        worker.reply_json(fold_reply(SUMMARY + " Later.", delete(1), delete(2)))  # 2 of the 3 left
        worker.reply_json(fold_reply(SUMMARY + " Later."))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        conversation = await compact_twice(proxy, engine)
        details = await conversation_details(proxy, conversation)

    assert (details["summary"], details["core_memory"], details["compacted_through"]) == (SUMMARY, FACTS, 11)
    assert len(worker.requests) == 8


async def test_a_fold_that_would_delete_most_of_core_memory_at_once_is_rejected(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY, *map(add, FACTS)))
    for _ in range(2):
        worker.reply_json(fold_reply(SUMMARY + " Later.", delete(1), delete(2), delete(3)))

    conversation = await compact_twice(proxy, engine)

    details = await conversation_details(proxy, conversation)
    assert (details["summary"], details["core_memory"], details["compacted_through"]) == (SUMMARY, FACTS, 11)
