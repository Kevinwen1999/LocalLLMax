"""Managed profiles: header-identified conversations, their transcripts and the global memory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import MANAGED_CONFIG, make_proxy
from tests.fakes import FakeLlamaServer
from tests.samples import ENGINE_OVERFLOW

SYSTEM = {"role": "system", "content": "You are a coding assistant."}
ASK = {"role": "user", "content": "Which database should the CLI use?"}


def completion(content: str, reasoning: str, completion_id: str = "chatcmpl-1") -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
            }
        ],
    }


@pytest.fixture
async def managed(tmp_path: Path, engine: FakeLlamaServer) -> AsyncIterator[httpx.AsyncClient]:
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=MANAGED_CONFIG) as client:
        yield client


async def send(
    proxy: httpx.AsyncClient,
    conversation_id: str,
    messages: list[dict[str, Any]],
    *,
    model: str = "qwen3.8-managed",
    **extra: Any,
) -> httpx.Response:
    return await proxy.post(
        "/v1/chat/completions",
        headers={"X-Conversation-Id": conversation_id},
        json={"model": model, "messages": messages, **extra},
    )


async def transcript(proxy: httpx.AsyncClient, conversation_id: str) -> list[dict[str, Any]]:
    response = await proxy.get(f"/admin/conversations/{conversation_id}/transcript")
    assert response.status_code == 200
    messages: list[dict[str, Any]] = response.json()["messages"]
    return messages


async def test_a_managed_turn_reaches_the_engine_and_is_kept_in_the_transcript(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "A CLI wants a single file."))

    response = await send(managed, "conv-1", [SYSTEM, ASK])

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "SQLite."
    [sent] = engine.requests
    assert sent["messages"] == [SYSTEM, ASK]
    transcript = await managed.get("/admin/conversations/conv-1/transcript")
    assert transcript.status_code == 200
    assert transcript.json()["messages"] == [
        SYSTEM,
        ASK,
        {"role": "assistant", "content": "SQLite.", "reasoning_content": "A CLI wants a single file."},
    ]


def tool_call_stream(completion_id: str = "chatcmpl-2") -> list[dict[str, Any]]:
    """A streamed reply that thinks, then calls a tool, in llama-server's chunk shapes."""

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    return [
        chunk({"role": "assistant", "content": None}),
        chunk({"reasoning_content": "I should check "}),
        chunk({"reasoning_content": "the schema first."}),
        chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"path": '}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"schema.sql"}'}}]}),
        chunk({}, finish="tool_calls"),
    ]


async def test_consecutive_turns_keep_their_thinking_and_extend_the_previous_prompt_exactly(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "A CLI wants a single file."))
    engine.reply_stream(tool_call_stream())
    engine.reply_json(completion("The schema has two tables.", "Read it."))

    await send(managed, "conv-1", [SYSTEM, ASK])
    # Harnesses echo replies back without their reasoning.
    first_reply = {"role": "assistant", "content": "SQLite."}
    follow_up = {"role": "user", "content": "Check the schema."}
    await send(managed, "conv-1", [SYSTEM, ASK, first_reply, follow_up], stream=True)
    echoed_call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "schema.sql"}'}}
        ],
    }
    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "CREATE TABLE ..."}
    await send(managed, "conv-1", [SYSTEM, ASK, first_reply, follow_up, echoed_call, tool_result])

    first, second, third = (sent["messages"] for sent in engine.requests)
    assert second[: len(first)] == first
    assert third[: len(second)] == second
    assert second[len(first):] == [
        {"role": "assistant", "content": "SQLite.", "reasoning_content": "A CLI wants a single file."},
        follow_up,
    ]
    assert third[len(second):] == [
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should check the schema first.",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "schema.sql"}'}}
            ],
        },
        tool_result,
    ]


async def test_different_conversation_ids_never_share_state(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("Postgres.", "Many writers."))

    await send(managed, "conv-a", [SYSTEM, ASK])
    await send(managed, "conv-b", [SYSTEM, ASK])

    assert engine.requests[1]["messages"] == [SYSTEM, ASK]
    a = await transcript(managed, "conv-a")
    b = await transcript(managed, "conv-b")
    assert a[-1]["content"] == "SQLite."
    assert b[-1]["content"] == "Postgres."
    assert (await managed.get("/admin/conversations/conv-c/transcript")).status_code == 404


GLOBAL = "Prefers Python. Works on Windows 10 with an RTX 3090."


async def test_global_memory_follows_the_system_prompt_in_every_managed_conversation(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    for _ in range(4):
        engine.reply_json(completion("ok", "fine"))
    await send(managed, "conv-a", [SYSTEM, ASK])
    await send(managed, "conv-b", [ASK])  # no system prompt of its own

    edited = await managed.put("/admin/global-memory", json={"text": GLOBAL})
    assert edited.status_code == 200
    assert (await managed.get("/admin/global-memory")).json() == {"text": GLOBAL}
    follow_up = {"role": "user", "content": "And for tests?"}
    await send(managed, "conv-a", [SYSTEM, ASK, {"role": "assistant", "content": "ok"}, follow_up])
    await send(managed, "conv-b", [ASK, {"role": "assistant", "content": "ok"}, follow_up])

    a_system = engine.requests[2]["messages"][0]
    assert a_system["role"] == "system"
    assert a_system["content"].startswith(SYSTEM["content"])
    assert a_system["content"].endswith(GLOBAL)
    b_system, b_first = engine.requests[3]["messages"][:2]
    assert b_system["role"] == "system" and b_system["content"].endswith(GLOBAL)
    assert b_first == ASK
    # The transcript keeps the harness's own system prompt, not the composed one.
    a = await transcript(managed, "conv-a")
    assert a[0] == SYSTEM


async def test_passthrough_requests_never_get_the_global_memory(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("ok", "fine"))
    await managed.put("/admin/global-memory", json={"text": GLOBAL})

    await managed.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": [SYSTEM, ASK]})

    assert engine.requests[0]["messages"] == [SYSTEM, ASK]


async def test_transcripts_and_global_memory_survive_a_proxy_restart(
    tmp_path: Path, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("Yes.", "Still."))
    upstream = httpx.ASGITransport(app=engine.app())
    async with make_proxy(tmp_path, upstream, config=MANAGED_CONFIG) as before:
        await before.put("/admin/global-memory", json={"text": GLOBAL})
        await send(before, "conv-1", [SYSTEM, ASK])

    async with make_proxy(tmp_path, upstream, config=MANAGED_CONFIG) as after:
        follow_up = {"role": "user", "content": "Still sure?"}
        await send(after, "conv-1", [SYSTEM, ASK, {"role": "assistant", "content": "SQLite."}, follow_up])
        kept = await transcript(after, "conv-1")
        memory = (await after.get("/admin/global-memory")).json()["text"]

    assert memory == GLOBAL
    assert [m["content"] for m in kept] == [SYSTEM["content"], ASK["content"], "SQLite.", "Still sure?", "Yes."]
    # The restarted proxy rebuilt the history from the stored transcript, thinking included.
    assert engine.requests[1]["messages"][2] == {"role": "assistant", "content": "SQLite.", "reasoning_content": "One file."}


async def test_the_fast_profile_runs_managed_with_thinking_off(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", ""))
    await managed.put("/admin/global-memory", json={"text": GLOBAL})

    await send(managed, "fast-1", [SYSTEM, ASK], model="qwen3.8-fast")

    [sent] = engine.requests
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_budget_tokens" not in sent
    assert sent["messages"][0]["content"].endswith(GLOBAL)
    assert (await transcript(managed, "fast-1"))[-1]["content"] == "SQLite."


async def test_a_managed_request_without_a_conversation_id_is_refused(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    response = await managed.post("/v1/chat/completions", json={"model": "qwen3.8-managed", "messages": [ASK]})

    assert response.status_code == 400
    assert "X-Conversation-Id" in response.json()["error"]["message"]
    assert engine.requests == []


async def test_a_history_that_does_not_continue_the_conversation_is_refused(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    await send(managed, "conv-1", [SYSTEM, ASK])

    edited = await send(managed, "conv-1", [SYSTEM, {"role": "user", "content": "Something else?"}])
    resent = await send(managed, "conv-1", [SYSTEM, ASK])

    assert edited.status_code == resent.status_code == 409
    assert edited.json()["error"]["code"] == "conversation_mismatch"
    assert len(engine.requests) == 1


async def test_an_oversized_managed_prompt_gets_the_context_length_error_and_records_nothing(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(ENGINE_OVERFLOW, status=400)

    response = await send(managed, "conv-1", [SYSTEM, ASK])

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"
    assert (await managed.get("/admin/conversations/conv-1/transcript")).status_code == 404


async def test_global_memory_edits_must_send_text(managed: httpx.AsyncClient) -> None:
    response = await managed.put("/admin/global-memory", json={"memory": "x"})

    assert response.status_code == 400


async def test_a_prompt_over_the_managed_window_is_refused_before_generating(
    tmp_path: Path, engine: FakeLlamaServer
) -> None:
    # The fake engine counts one token per word; the window is far below the server's context.
    engine.reply_json(completion("SQLite.", "One file."))
    config = MANAGED_CONFIG + "\n[managed]\nwindow_tokens = 40\n"
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        first = await send(proxy, "conv-1", [SYSTEM, ASK])
        long_message = {"role": "user", "content": "word " * 50}
        refused = await send(proxy, "conv-1", [SYSTEM, ASK, {"role": "assistant", "content": "SQLite."}, long_message])
        kept = await transcript(proxy, "conv-1")

    assert first.status_code == 200
    assert refused.status_code == 400
    error = refused.json()["error"]
    assert error["code"] == "context_length_exceeded"
    assert "40-token window" in error["message"]
    assert "X-Conversation-Id" in error["message"]  # trimming wouldn't help; a new conversation does
    assert len(engine.requests) == 1
    assert len(kept) == 3


async def test_a_stream_that_breaks_off_is_not_recorded_and_the_turn_can_be_resent(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    broken = tool_call_stream()[:3] + [{"error": {"code": 500, "message": "slot crashed"}}]
    engine.reply_stream(broken)
    engine.reply_json(completion("SQLite.", "One file."))

    await send(managed, "conv-1", [SYSTEM, ASK], stream=True)
    resent = await send(managed, "conv-1", [SYSTEM, ASK])

    assert resent.status_code == 200
    assert [m["role"] for m in await transcript(managed, "conv-1")] == ["system", "user", "assistant"]


async def test_harness_echo_differences_still_continue_the_conversation(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(tool_call_stream())
    engine.reply_json(completion("Two tables.", "Read it."))
    await send(managed, "conv-1", [SYSTEM, ASK], stream=True)

    # Re-serialised arguments, no tool-call id, and the reasoning dropped.
    echoed_call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": '{"path":"schema.sql"}'}}],
    }
    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "CREATE TABLE ..."}
    response = await send(managed, "conv-1", [{**SYSTEM, "content": SYSTEM["content"] + "\n"}, ASK, echoed_call, tool_result])

    assert response.status_code == 200
    # The engine still sees the stored reply, with its thinking and original arguments.
    assert engine.requests[1]["messages"][2]["reasoning_content"] == "I should check the schema first."
