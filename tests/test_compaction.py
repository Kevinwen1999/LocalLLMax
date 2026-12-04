"""Compaction: long managed conversations stay near their target size, with a summary and snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.compacting import (
    SUMMARY,
    answer,
    compact_twice,
    condense_reply,
    converse,
    fold_reply,
    question,
    snapshots,
    step,
    step_reply,
    step_result,
    thinking,
    wait_for_background,
)
from tests.conftest import COMPACTING_CONFIG, make_proxy, upstreams
from tests.conversations import SYSTEM, completion, conversation_details, conversation_of, send, transcript
from tests.fakes import FakeLlamaServer


@pytest.fixture
def proxy(compacting: httpx.AsyncClient) -> httpx.AsyncClient:
    return compacting


def words(messages: list[dict[str, Any]]) -> int:
    """The prompt's size as the fake engine counts it."""
    return sum(
        1 + len(str(m.get("content") or "").split()) + len(str(m.get("reasoning_content") or "").split())
        for m in messages
    )


async def test_a_conversation_past_the_trigger_is_compacted_to_about_the_target(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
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
    worker.reply_json(fold_reply(SUMMARY))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    kept = await transcript(proxy, conversation)

    assert kept == [
        SYSTEM,
        *(m for k in range(1, 5) for m in (question(k), {**answer(k), "reasoning_content": thinking(k)})),
    ]


async def test_the_worker_folds_the_removed_turns_without_their_thinking_as_structured_output(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
    await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    [request] = worker.requests
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["schema"]["required"] == ["summary", "changes"]
    folded = request["messages"][-1]["content"]
    assert question(1)["content"] in folded and answer(2)["content"] in folded
    assert question(3)["content"] not in folded
    assert "Thinking" not in folded


async def test_each_compaction_saves_a_snapshot_and_the_next_one_builds_on_the_summary(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
    worker.reply_json(fold_reply(SUMMARY + " It uses SQLite with two tables."))
    conversation = await compact_twice(proxy, engine)

    assert [(s["compacted_through"], s["summary"]) for s in await snapshots(proxy, conversation)] == [
        (5, SUMMARY),
        # The first summary now takes room too, so three more turns fold to reach the target.
        (11, SUMMARY + " It uses SQLite with two tables."),
    ]
    assert SUMMARY in worker.requests[1]["messages"][-1]["content"]  # the summary so far is folded forward


async def test_between_compactions_each_prompt_extends_the_previous_one_exactly(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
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
    worker.reply_json(fold_reply(SUMMARY), delay=0.5)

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


async def test_a_fold_the_worker_gets_wrong_is_tried_again_at_once(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(completion("not json", ""))
    worker.reply_json(fold_reply(SUMMARY))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    details = await conversation_details(proxy, conversation)
    assert (details["summary"], details["compacted_through"]) == (SUMMARY, 5)
    assert len(worker.requests) == 2


def cut_off(reply: dict[str, Any]) -> dict[str, Any]:
    """The worker's reply, as if it had run into its token limit."""
    reply["choices"][0]["finish_reason"] = "length"
    return reply


async def test_a_fold_cut_off_at_the_workers_token_limit_is_tried_again_even_if_it_parses(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(cut_off(fold_reply("The user is designing the")))
    worker.reply_json(fold_reply(SUMMARY))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)

    assert (await conversation_details(proxy, conversation))["summary"] == SUMMARY
    assert worker.requests[0]["max_tokens"] == 4096


async def test_the_workers_token_limit_is_configurable(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
    config = COMPACTING_CONFIG + "worker_max_tokens = 3000\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)

    assert worker.requests[0]["max_tokens"] == 3000


BUDGET_CONFIG = COMPACTING_CONFIG + "summary_budget_words = 5\n"
CONDENSED = "Designing a CLI's storage."


async def test_a_summary_over_its_budget_is_condensed_by_the_worker(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))  # 10 words, over the budget of 5
    worker.reply_json(condense_reply(CONDENSED))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=BUDGET_CONFIG) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        details = await conversation_details(proxy, conversation)

    assert details["summary"] == CONDENSED
    condense = worker.requests[1]
    assert SUMMARY in condense["messages"][-1]["content"]
    assert "5 words" in condense["messages"][0]["content"]


async def test_a_condensed_summary_handed_back_unshortened_is_asked_for_again(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
    worker.reply_json(condense_reply(SUMMARY))  # the real worker does this about one try in four
    worker.reply_json(condense_reply(CONDENSED))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=BUDGET_CONFIG) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        details = await conversation_details(proxy, conversation)

    assert details["summary"] == CONDENSED
    assert len(worker.requests) == 3
    # A try with the same input and temperature tends to come back the same.
    assert worker.requests[2]["temperature"] > worker.requests[1]["temperature"]


async def test_only_the_folds_final_summary_must_be_within_budget(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # Each question and answer is a pass of its own.
    config = BUDGET_CONFIG + "compaction_fold_chars = 150\n"
    worker.reply_json(fold_reply(SUMMARY))
    for _ in range(3):
        worker.reply_json(condense_reply(SUMMARY))  # the first pass's summary won't condense
    worker.reply_json(fold_reply(CONDENSED))  # but the second pass's is within budget
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        details = await conversation_details(proxy, conversation)

    assert details["summary"] == CONDENSED


async def test_a_summary_the_worker_cannot_bring_within_budget_counts_as_a_failed_fold(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    for _ in range(2):
        worker.reply_json(fold_reply(SUMMARY))
        for _ in range(3):
            worker.reply_json(condense_reply(SUMMARY + " Still too long."))
    async with make_proxy(tmp_path, upstreams(engine, worker), config=BUDGET_CONFIG) as proxy:
        conversation = await converse(proxy, engine, range(1, 5))
        await wait_for_background(proxy)
        details = await conversation_details(proxy, conversation)

    assert (details["summary"], details["compacted_through"]) == ("", 5)
    assert len(worker.requests) == 8


async def test_an_unreachable_worker_leaves_the_turns_in_view_for_a_later_turn(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # Nothing is wrong with the conversation, so its turns aren't dropped unfolded.
    worker.reply_json({"error": {"message": "Loading model"}}, status=503)
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)
    unchanged = await conversation_details(proxy, conversation)
    worker.reply_json(fold_reply(SUMMARY))

    await converse(proxy, engine, range(5, 6))
    await wait_for_background(proxy)

    assert (unchanged["summary"], unchanged["compacted_through"]) == ("", 0)
    assert len(worker.requests) == 2  # no immediate retry against a worker that isn't there
    assert (await conversation_details(proxy, conversation))["summary"] == SUMMARY


async def test_a_fold_that_fails_twice_still_takes_the_turns_out_of_view(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)
    worker.reply_json(completion("not json", ""))
    worker.reply_json(cut_off(completion('{"summary": "cut off', "")))

    await converse(proxy, engine, range(5, 7))
    await wait_for_background(proxy)
    await converse(proxy, engine, range(7, 8))

    # The summary and core memory stay as they were; the turns leave the view all the same, so
    # the prompt is back near the target instead of growing on.
    details = await conversation_details(proxy, conversation)
    assert (details["summary"], details["compacted_through"]) == (SUMMARY, 11)
    prompt = engine.requests[-1]["messages"]
    assert prompt[1] == question(6)
    assert words(prompt) < 120
    assert len(worker.requests) == 3
    assert "could not fold" in caplog.text and "out of view without folding" in caplog.text


async def test_a_long_agent_turn_is_compacted_between_steps_keeping_its_request_in_view(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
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
    worker.reply_json(fold_reply(SUMMARY))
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


async def test_the_prompt_is_sized_with_the_thinking_level_the_model_is_told(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    # The template writes the level into the system message, so it counts towards the trigger.
    engine.reply_json(completion(answer(1)["content"], thinking(1)))

    await send(proxy, None, [SYSTEM, question(1)], reasoning_effort="low")
    await wait_for_background(proxy)

    assert engine.template_requests
    assert all(r["chat_template_kwargs"] == {"reasoning_effort": "low"} for r in engine.template_requests)


async def test_removed_messages_too_long_for_one_pass_are_folded_in_several(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply("First pass."))
    worker.reply_json(fold_reply(SUMMARY))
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
    worker.reply_json(fold_reply(SUMMARY), delay=0.3)
    worker.reply_json(fold_reply(SUMMARY + " Later."))

    conversation = await converse(proxy, engine, range(1, 7))  # turns 5 and 6 arrive mid-compaction
    await wait_for_background(proxy)

    assert [s["summary"] for s in await snapshots(proxy, conversation)] == [SUMMARY, SUMMARY + " Later."]
