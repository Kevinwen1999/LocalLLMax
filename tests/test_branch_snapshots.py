"""Branches of compacted conversations start from the parent's snapshot at their branch point."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from tests.compacting import (
    SUMMARY,
    add,
    answer,
    compact_twice,
    fold_reply,
    question,
    snapshots,
    step,
    step_reply,
    step_result,
    thinking,
    update,
    wait_for_background,
)
from tests.conversations import SYSTEM, completion, conversation_details, conversation_of, send
from tests.fakes import FakeLlamaServer

SQLITE = "The CLI stores its data in SQLite."
POSTGRES = "The CLI stores its data in Postgres."
NAME = "The CLI is called stowaway."
LATER_SUMMARY = SUMMARY + " It later moved to Postgres."


@pytest.fixture
def proxy(compacting: httpx.AsyncClient) -> httpx.AsyncClient:
    return compacting


def edited(k: int) -> dict[str, Any]:
    return {"role": "user", "content": f"Question {k} asks instead about the cache of this tool?"}


def history_until(k: int) -> list[dict[str, Any]]:
    """The parent's history as the harness echoes it, up to (not including) question k."""
    return [SYSTEM, *(m for j in range(1, k) for m in (question(j), answer(j)))]


async def compacted_parent(proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer) -> str:
    """A conversation compacted twice: through message 5 (turns 1-2), then through 11 (turns 3-5)."""
    worker.reply_json(fold_reply(SUMMARY, add(SQLITE)))
    worker.reply_json(fold_reply(LATER_SUMMARY, update(1, POSTGRES), add(NAME)))
    return await compact_twice(proxy, engine)


async def branch_at(proxy: httpx.AsyncClient, engine: FakeLlamaServer, k: int) -> str:
    """Edit question k of the parent, starting a branch there; the branch's id."""
    engine.reply_json(completion("Cached answer.", "Weighs caching."))
    return conversation_of(await send(proxy, None, [*history_until(k), edited(k)]))


async def test_a_branch_after_a_compaction_starts_from_the_snapshot_at_its_branch_point(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    parent = await compacted_parent(proxy, engine, worker)

    branch = await branch_at(proxy, engine, 4)  # between the two compactions

    details = await conversation_details(proxy, branch)
    assert (details["parent_id"], details["branch_point"]) == (parent, 7)
    assert (details["summary"], details["core_memory"], details["compacted_through"]) == (SUMMARY, [SQLITE], 5)
    prompt = engine.requests[-1]["messages"]
    assert prompt[0]["content"] == (
        f"{SYSTEM['content']}\n\n## Facts from this conversation\n\n- {SQLITE}\n\n"
        f"## Earlier in this conversation\n\n{SUMMARY}"
    )
    assert prompt[1:] == [question(3), {**answer(3), "reasoning_content": thinking(3)}, edited(4)]
    # The branch keeps the snapshots it shares with its parent.
    assert [s["compacted_through"] for s in await snapshots(proxy, branch)] == [5]


async def test_facts_from_the_parent_after_the_branch_point_never_reach_the_branch(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    await compacted_parent(proxy, engine, worker)

    branch = await branch_at(proxy, engine, 4)

    details = await conversation_details(proxy, branch)
    system = engine.requests[-1]["messages"][0]["content"]
    for later in (POSTGRES, NAME, LATER_SUMMARY):
        assert later not in system
        assert later not in details["summary"] and later not in details["core_memory"]


async def test_a_branch_before_any_compaction_starts_with_no_summary_or_core_memory(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    await compacted_parent(proxy, engine, worker)

    branch = await branch_at(proxy, engine, 2)  # before the first compaction

    details = await conversation_details(proxy, branch)
    assert (details["summary"], details["core_memory"], details["compacted_through"]) == ("", [], 0)
    assert engine.requests[-1]["messages"] == [
        SYSTEM, question(1), {**answer(1), "reasoning_content": thinking(1)}, edited(2)
    ]
    assert await snapshots(proxy, branch) == []


async def test_a_branch_compacts_forward_from_its_snapshot(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    await compacted_parent(proxy, engine, worker)
    branch = await branch_at(proxy, engine, 4)
    worker.reply_json(fold_reply(SUMMARY + " Then caching.", add(NAME)))

    # Two more turns in the branch take its prompt past the trigger.
    history = [*history_until(4), edited(4), {"role": "assistant", "content": "Cached answer."}]
    for k in (5, 6):
        history.append(question(k))
        engine.reply_json(completion(answer(k)["content"], thinking(k)))
        await send(proxy, None, history)
        history.append(answer(k))
    await wait_for_background(proxy)

    folded = worker.requests[-1]["messages"][-1]["content"]
    # It folds on from the snapshot: the summary and core memory so far, then the branch's own turns.
    assert f"Summary so far:\n{SUMMARY}" in folded and f"1. {SQLITE}" in folded
    assert question(3)["content"] in folded and question(2)["content"] not in folded
    details = await conversation_details(proxy, branch)
    assert details["core_memory"] == [SQLITE, NAME]
    assert details["compacted_through"] > 5


async def test_branching_leaves_the_parent_unchanged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    parent = await compacted_parent(proxy, engine, worker)
    before = (await conversation_details(proxy, parent), await snapshots(proxy, parent))

    await branch_at(proxy, engine, 4)
    await branch_at(proxy, engine, 2)
    await wait_for_background(proxy)

    assert (await conversation_details(proxy, parent), await snapshots(proxy, parent)) == before
    assert before[0]["core_memory"] == [POSTGRES, NAME]


async def test_regenerating_a_step_right_after_a_compaction_cut_keeps_the_steps_before_it_in_view(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
    # An agent turn compacted after its fourth step, through step 3: the view starts at step 3.
    history: list[dict[str, Any]] = [SYSTEM, question(1)]
    for k in range(1, 5):
        engine.reply_json(step_reply(k))
        await send(proxy, None, history)
        history += [step(k), step_result(k)]
    await wait_for_background(proxy)

    # Regenerate step 3: the branch shares everything before it, and nothing after the cut.
    engine.reply_json(step_reply(3))
    branch = conversation_of(await send(proxy, None, history[:6]))

    prompt = engine.requests[-1]["messages"]
    assert prompt[1] == question(1) and prompt[-1] == step_result(2)
    assert (await conversation_details(proxy, branch))["compacted_through"] == 0
