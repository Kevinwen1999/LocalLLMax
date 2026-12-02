"""Answer retries (GLOSSARY.md): a managed reply whose model thought but ended with no text and
no tool calls is continued once, after its thinking, within the same reply."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from tests.conversations import (
    ASK,
    SYSTEM,
    completion,
    engine_event,
    events_of,
    reply,
    said,
    send,
    transcript,
    usage,
    user,
)
from tests.fakes import FakeLlamaServer, parse_sse

THOUGHT = "Need answer: SQLite, one file. Final."
ANSWER = "SQLite: the CLI keeps everything in one file."


def empty_answer(thought: str = THOUGHT, completion_id: str = "chatcmpl-empty") -> dict[str, Any]:
    """The engine's reply that thinks, then ends without saying anything."""
    return completion("", thought, completion_id)


def continuation(content: str = ANSWER, thought: str = THOUGHT) -> dict[str, Any]:
    """The engine's whole reply to a retry: llama-server's message repeats the prefilled
    thinking, with what it wrote after it."""
    return completion(content, thought, "chatcmpl-retry")


def streamed_empty_answer(thought: str = THOUGHT) -> list[dict[str, Any]]:
    """The engine's streamed reply that thinks, then ends without saying anything."""
    return [
        engine_event({"role": "assistant", "content": None}, completion_id="chatcmpl-empty"),
        engine_event({"reasoning_content": thought}, completion_id="chatcmpl-empty"),
        engine_event(finish="stop", completion_id="chatcmpl-empty", tokens=usage(100, 31)),
    ]


def streamed_continuation(*pieces: str) -> list[dict[str, Any]]:
    """The engine's streamed reply to a retry: only what it wrote after the prefilled thinking."""
    return [
        engine_event({"role": "assistant", "content": None}, completion_id="chatcmpl-retry"),
        *(engine_event({"content": piece}, completion_id="chatcmpl-retry") for piece in pieces),
        engine_event(finish="stop", completion_id="chatcmpl-retry", tokens=usage(131, 12)),
    ]


async def test_an_empty_answer_is_continued_after_its_thinking_and_the_harness_gets_the_answer(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(empty_answer())
    engine.reply_json(continuation())

    response = await send(managed, "conv-1", [SYSTEM, ASK])

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == "chatcmpl-empty"
    assert payload["choices"][0]["message"] == {"role": "assistant", "content": ANSWER, "reasoning_content": THOUGHT}
    first, retry = engine.requests
    assert retry["messages"] == [*first["messages"], {"role": "assistant", "content": "", "reasoning_content": THOUGHT}]
    # Continued after the thinking: llama-server would resume the thinking of its own accord.
    assert (retry["continue_final_message"], retry["add_generation_prompt"]) == ("content", False)
    assert "continue_final_message" not in first


async def test_a_streamed_empty_answer_is_continued_after_its_thinking_within_the_same_stream(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(streamed_empty_answer())
    engine.reply_stream(streamed_continuation("SQLite: the CLI keeps ", "everything in one file."))

    response = await send(managed, "conv-1", [SYSTEM, ASK], stream=True)

    assert response.status_code == 200
    assert parse_sse(response.content)[-1] == "[DONE]"
    events = events_of(response.content)
    assert said(events, "reasoning_content") == THOUGHT
    assert said(events, "content") == ANSWER
    assert {event["id"] for event in events} == {"chatcmpl-empty"}
    finishes = [event["choices"][0]["finish_reason"] for event in events if event.get("choices")]
    assert finishes[-1] == "stop" and not any(finishes[:-1])
    assert events[-1]["usage"] == usage(100 + 131, 31 + 12)
    first, retry = (request["messages"] for request in engine.requests)
    assert retry == [*first, {"role": "assistant", "content": "", "reasoning_content": THOUGHT}]


@pytest.mark.parametrize("stream", [False, True])
async def test_the_next_turn_shows_the_model_the_continued_reply_as_its_retry_saw_it(
    managed: httpx.AsyncClient, engine: FakeLlamaServer, stream: bool
) -> None:
    if stream:
        engine.reply_stream(streamed_empty_answer())
        engine.reply_stream(streamed_continuation(ANSWER))
    else:
        engine.reply_json(empty_answer())
        engine.reply_json(continuation())
    engine.reply_json(completion("Yes.", "Simple."))
    follow_up = user("Is that enough for the CLI?")

    await send(managed, "conv-1", [SYSTEM, ASK], stream=stream)
    await send(managed, "conv-1", [SYSTEM, ASK, reply(ANSWER), follow_up])

    first, retry, next_turn = (request["messages"] for request in engine.requests)
    whole = {"role": "assistant", "content": ANSWER, "reasoning_content": THOUGHT}
    # The retry's prefill, continued with its answer, is the reply the next turn shows.
    assert retry == [*first, prefill_of(whole)]
    assert next_turn == [*first, whole, follow_up]
    assert (await transcript(managed, "conv-1"))[2] == whole


def prefill_of(whole: dict[str, Any]) -> dict[str, Any]:
    """The start of a reply's message, its thinking, as the retry sent it to be continued."""
    return {**whole, "content": ""}


@pytest.mark.parametrize("stream", [False, True])
async def test_a_retry_that_is_empty_too_reaches_the_harness_empty_with_a_warning_and_is_not_retried(
    managed: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture, stream: bool
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")
    if stream:
        engine.reply_stream(streamed_empty_answer())
        engine.reply_stream(streamed_continuation())
    else:
        engine.reply_json(empty_answer())
        engine.reply_json(continuation(""))

    response = await send(managed, "conv-1", [SYSTEM, ASK], stream=stream)

    assert response.status_code == 200
    if stream:
        events = events_of(response.content)
        assert (said(events, "reasoning_content"), said(events, "content")) == (THOUGHT, "")
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
    else:
        message = response.json()["choices"][0]["message"]
        assert (message["reasoning_content"], message["content"]) == (THOUGHT, "")
    assert len(engine.requests) == 2
    retries = [r for r in caplog.records if r.name == "localllmax.lookup"]
    retried, still_empty = (r for r in retries if "chatcmpl-empty" in r.getMessage())
    assert retried.levelno == logging.INFO and "conv-1" in retried.getMessage()
    assert still_empty.levelno == logging.WARNING and "conv-1" in still_empty.getMessage()


@pytest.mark.parametrize("stream", [False, True])
async def test_a_retry_the_engine_refuses_leaves_the_harness_the_empty_reply_with_a_warning(
    managed: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture, stream: bool
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")
    if stream:
        engine.reply_stream(streamed_empty_answer())
    else:
        engine.reply_json(empty_answer())
    engine.reply_json({"error": {"code": 400, "message": "Cannot continue this message."}}, status=400)

    response = await send(managed, "conv-1", [SYSTEM, ASK], stream=stream)

    assert response.status_code == 200
    if stream:
        events = events_of(response.content)
        assert "error" not in events[-1] and events[-1]["choices"][0]["finish_reason"] == "stop"
        assert said(events, "content") == ""
    else:
        assert response.json()["choices"][0]["message"]["content"] == ""
    assert (await transcript(managed, "conv-1"))[-1] == {"role": "assistant", "content": "", "reasoning_content": THOUGHT}
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "chatcmpl-empty" in warning and "Cannot continue this message." in warning


@pytest.mark.parametrize(
    ("thought", "finish"), [("", "stop"), (THOUGHT, "length")], ids=["without thinking", "on the output cap"]
)
async def test_a_reply_that_is_not_an_empty_answer_is_not_retried(
    managed: httpx.AsyncClient, engine: FakeLlamaServer, thought: str, finish: str
) -> None:
    cut_off = empty_answer(thought)
    cut_off["choices"][0]["finish_reason"] = finish
    engine.reply_json(cut_off)

    response = await send(managed, "conv-1", [SYSTEM, ASK], max_tokens=64)

    assert response.json()["choices"][0]["finish_reason"] == finish
    assert len(engine.requests) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_a_retry_that_cannot_reach_the_engine_leaves_the_harness_the_empty_reply(
    managed: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture, stream: bool
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")
    if stream:
        engine.reply_stream(streamed_empty_answer())
    else:
        engine.reply_json(empty_answer())
    engine.fail_connection()

    response = await send(managed, "conv-1", [SYSTEM, ASK], stream=stream)

    assert response.status_code == 200
    if stream:
        events = events_of(response.content)
        assert events[-1]["choices"][0]["finish_reason"] == "stop" and said(events, "content") == ""
    else:
        assert response.json()["choices"][0]["message"]["content"] == ""
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "chatcmpl-empty" in warning and "ConnectError" in warning
