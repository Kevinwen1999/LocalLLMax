"""Compaction: long managed conversations stay near their target size, with a summary and snapshots."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import MANAGED_CONFIG, make_proxy, upstreams
from tests.conversations import SYSTEM, completion, conversation_details, conversation_of, send, transcript
from tests.fakes import FakeLlamaServer

# The fake engine counts one token per word: the system prompt line is 6 tokens, each turn 32
# (a 10-word question, then a 10-word answer with 10 words of thinking). Four turns pass the
# trigger; dropping the oldest two brings the prompt under the target.
COMPACTING_CONFIG = MANAGED_CONFIG + """
[managed]
compaction_trigger_tokens = 120
compaction_target_tokens = 80
"""
SUMMARY = "The user is designing the storage layer of a CLI."


def question(k: int) -> dict[str, Any]:
    return {"role": "user", "content": f"Question {k} asks about the storage layer of this tool?"}


def answer(k: int) -> dict[str, Any]:
    """The reply as the harness echoes it: without its thinking."""
    return {"role": "assistant", "content": f"Answer {k} explains the storage layer of this tool clearly."}


def thinking(k: int) -> str:
    return f"Thinking {k} weighs the options for this storage layer here."


def summary_reply(summary: str) -> dict[str, Any]:
    return completion(json.dumps({"summary": summary}), "")


@pytest.fixture
async def proxy(tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer) -> AsyncIterator[httpx.AsyncClient]:
    async with make_proxy(tmp_path, upstreams(engine, worker), config=COMPACTING_CONFIG) as client:
        yield client


async def converse(proxy: httpx.AsyncClient, engine: FakeLlamaServer, turns: range) -> str:
    """Run turns `turns` of one conversation (each answered by the fake engine); its id."""
    history: list[dict[str, Any]] = [SYSTEM]
    conversation = None
    for k in range(1, turns.stop):
        history.append(question(k))
        if k in turns:
            engine.reply_json(completion(answer(k)["content"], thinking(k)))
            conversation = conversation_of(await send(proxy, None, history))
        history.append(answer(k))
    assert conversation is not None
    return conversation


async def wait_for_background(proxy: httpx.AsyncClient) -> None:
    assert (await proxy.post("/admin/background/wait")).status_code == 200


def words(messages: list[dict[str, Any]]) -> int:
    """The prompt's size as the fake engine counts it."""
    return sum(
        1 + len(str(m.get("content") or "").split()) + len(str(m.get("reasoning_content") or "").split())
        for m in messages
    )


async def test_a_conversation_past_the_trigger_is_compacted_to_about_the_target(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    await converse(proxy, engine, range(5, 6))

    prompt = engine.requests[-1]["messages"]
    assert prompt[0]["role"] == "system"
    assert prompt[0]["content"].startswith(SYSTEM["content"])
    assert prompt[0]["content"].endswith(f"## Earlier in this conversation\n\n{SUMMARY}")
    # The two oldest turns, and their thinking, are gone; the rest are as recorded.
    assert prompt[1:] == [
        question(3), {**answer(3), "reasoning_content": thinking(3)},
        question(4), {**answer(4), "reasoning_content": thinking(4)},
        question(5),
    ]
    assert words(prompt) < 120
    details = await conversation_details(proxy, conversation)
    assert (details["summary"], details["compacted_through"]) == (SUMMARY, 5)


async def test_the_transcript_keeps_every_compacted_message_word_for_word(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    kept = await transcript(proxy, conversation)

    assert kept == [
        SYSTEM,
        *(m for k in range(1, 5) for m in (question(k), {**answer(k), "reasoning_content": thinking(k)})),
    ]


async def test_the_summarizer_gets_the_removed_turns_without_their_thinking_as_structured_output(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY))
    await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    [request] = worker.requests
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["schema"]["required"] == ["summary"]
    folded = request["messages"][-1]["content"]
    assert question(1)["content"] in folded and answer(2)["content"] in folded
    assert question(3)["content"] not in folded
    assert "Thinking" not in folded


async def test_each_compaction_saves_a_snapshot_and_the_next_one_builds_on_the_summary(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY))
    worker.reply_json(summary_reply(SUMMARY + " It uses SQLite with two tables."))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)
    await converse(proxy, engine, range(5, 7))
    await wait_for_background(proxy)

    snapshots = (await proxy.get(f"/admin/conversations/{conversation}/snapshots")).json()["snapshots"]

    assert [(s["compacted_through"], s["summary"]) for s in snapshots] == [
        (5, SUMMARY),
        # The first summary now takes room too, so three more turns fold to reach the target.
        (11, SUMMARY + " It uses SQLite with two tables."),
    ]
    assert SUMMARY in worker.requests[1]["messages"][-1]["content"]  # the summary so far is folded forward


async def test_between_compactions_each_prompt_extends_the_previous_one_exactly(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY))
    await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)
    await converse(proxy, engine, range(5, 7))

    prompts = [sent["messages"] for sent in engine.requests]
    before, after = prompts[:4], prompts[4:]
    for earlier, later in [*zip(before, before[1:]), *zip(after, after[1:])]:
        assert later[: len(earlier)] == earlier
    # Compaction is the one point where the start of the prompt changes.
    assert after[0][0] != before[-1][0]


async def test_compaction_runs_after_the_reply_and_the_harness_never_waits_for_it(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY), delay=0.5)

    conversation = await converse(proxy, engine, range(1, 5))

    # The reply is back while the slow summary is still being written.
    assert (await conversation_details(proxy, conversation))["summary"] == ""
    await wait_for_background(proxy)
    assert (await conversation_details(proxy, conversation))["summary"] == SUMMARY


async def test_a_prompt_past_the_trigger_is_answered_not_refused(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    engine.reply_json(completion("Noted.", "Long."))

    response = await send(proxy, None, [SYSTEM, {"role": "user", "content": "word " * 200}])
    await wait_for_background(proxy)

    assert response.status_code == 200
    # A single turn can't be compacted; it stays in view until later turns can be.
    assert worker.requests == []


async def test_a_summary_the_worker_cannot_write_leaves_the_conversation_as_it_was(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(completion("not json", ""))
    worker.reply_json(summary_reply(SUMMARY))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)
    unchanged = await conversation_details(proxy, conversation)

    await converse(proxy, engine, range(5, 6))
    await wait_for_background(proxy)

    assert (unchanged["summary"], unchanged["compacted_through"]) == ("", 0)
    assert engine.requests[4]["messages"][1] == question(1)  # still in view
    # The next turn tries again, and succeeds.
    assert (await conversation_details(proxy, conversation))["summary"] == SUMMARY


def step(k: int) -> dict[str, Any]:
    """One step of an agent turn, as the harness echoes it: a tool call, without its thinking."""
    return {
        "role": "assistant",
        "content": f"Step {k} reads the next file of this project now.",
        "tool_calls": [{"id": f"call_{k}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
    }


def step_result(k: int) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": f"call_{k}", "content": f"Result {k} shows the contents of the next file."}


def step_reply(k: int) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{k}",
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {**step(k), "reasoning_content": thinking(k)}}],
    }


async def test_a_long_agent_turn_is_compacted_between_steps_keeping_its_request_in_view(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY))
    # One user request, then tool step after tool step: there is no later user message to cut at.
    history: list[dict[str, Any]] = [SYSTEM, question(1)]
    for k in range(1, 6):
        engine.reply_json(step_reply(k))
        await send(proxy, None, history)
        history += [step(k), step_result(k)]
        if k == 4:
            await wait_for_background(proxy)

    prompt = engine.requests[-1]["messages"]
    assert prompt[0]["content"].endswith(SUMMARY)
    # Steps 1 and 2 left the view; the request that started the turn is still there, before step 3.
    assert prompt[1:] == [
        question(1),
        {**step(3), "reasoning_content": thinking(3)}, step_result(3),
        {**step(4), "reasoning_content": thinking(4)}, step_result(4),
    ]


async def test_tool_definitions_count_towards_the_trigger(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY))
    tools = [{"type": "function", "function": {"name": "read_file", "description": "word " * 80, "parameters": {}}}]
    history: list[dict[str, Any]] = [SYSTEM]
    conversation = None
    for k in (1, 2):
        history.append(question(k))
        engine.reply_json(completion(answer(k)["content"], thinking(k)))
        conversation = conversation_of(await send(proxy, None, history, tools=tools))
        history.append(answer(k))
    await wait_for_background(proxy)

    # Two turns alone are well under the trigger; with the tools they are past it.
    assert conversation is not None
    assert (await conversation_details(proxy, conversation))["summary"] == SUMMARY


async def test_removed_messages_too_long_for_one_pass_are_folded_in_several(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply("First pass."))
    worker.reply_json(summary_reply(SUMMARY))
    config = COMPACTING_CONFIG + "compaction_fold_chars = 150\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        details = await conversation_details(proxy, conversation)

    first, second = (request["messages"][-1]["content"] for request in worker.requests)
    assert question(1)["content"] in first and question(2)["content"] not in first
    assert question(2)["content"] in second
    assert "Summary so far:\nFirst pass." in second
    assert details["summary"] == SUMMARY


async def test_a_turn_recorded_during_a_compaction_is_checked_again_after_it(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(summary_reply(SUMMARY), delay=0.3)
    worker.reply_json(summary_reply(SUMMARY + " Later."))

    conversation = await converse(proxy, engine, range(1, 7))  # turns 5 and 6 arrive mid-compaction
    await wait_for_background(proxy)

    snapshots = (await proxy.get(f"/admin/conversations/{conversation}/snapshots")).json()["snapshots"]
    assert [s["summary"] for s in snapshots] == [SUMMARY, SUMMARY + " Later."]
