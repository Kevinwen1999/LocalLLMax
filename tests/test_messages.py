"""Anthropic Messages passthrough: `/v1/messages` forwarded to llama-server's own Messages endpoint."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import MANAGED_CONFIG, make_proxy
from tests.fakes import FakeLlamaServer, sse
from tests.samples import BUDGET_MESSAGE, ENGINE_OVERFLOW, FIVE_TOKEN_REASONING, LOOPING, VARIED

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Why is the sky blue?"}]

# Shaped like llama-server b12835's non-streamed Messages reply.
MESSAGE: dict[str, Any] = {
    "id": "chatcmpl-7",
    "type": "message",
    "role": "assistant",
    "model": "qwen3.8-27b",
    "content": [
        {"type": "thinking", "thinking": "Short wavelengths scatter more.", "signature": ""},
        {"type": "text", "text": "Rayleigh scattering."},
        {"type": "tool_use", "id": "call_2", "name": "search", "input": {"query": "Rayleigh"}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"cache_read_input_tokens": 0, "input_tokens": 12, "output_tokens": 9},
}


async def test_non_streamed_request_reaches_the_engine_messages_endpoint_and_returns_its_reply(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(MESSAGE)

    response = await proxy.post(
        "/v1/messages",
        json={"model": "qwen3.8-passthrough", "max_tokens": 1024, "system": "Be brief.", "messages": MESSAGES},
    )

    assert response.status_code == 200
    assert response.json() == MESSAGE
    assert engine.paths == ["/v1/messages"]
    [sent] = engine.requests
    assert sent["model"] == "qwen3.8-27b"
    assert sent["system"] == "Be brief."
    assert sent["messages"] == MESSAGES
    assert sent["max_tokens"] == 1024


def message_stream(
    thinking: list[str], *, message_id: str = "chatcmpl-7", stop_reason: str = "tool_use"
) -> list[dict[str, Any]]:
    """An Anthropic-format event stream shaped like llama-server's: thinking, then a tool call."""
    return [
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "qwen3.8-27b",
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"cache_read_input_tokens": 300, "input_tokens": 20, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": piece}}
            for piece in thinking
        ),
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": ""}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"path": "README.md"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 42},
        },
        {"type": "message_stop"},
    ]


async def test_streamed_reply_returns_the_engine_event_stream_unchanged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    events = message_stream(["The user wants the README. ", "I'll read it."])
    engine.reply_stream(events)

    response = await proxy.post(
        "/v1/messages",
        json={"model": "qwen3.8-passthrough", "max_tokens": 1024, "messages": MESSAGES, "stream": True},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == b"".join(sse(event) for event in events)
    assert engine.paths == ["/v1/messages"]


# llama-server's Messages endpoint reads only temperature, top_p, top_k, stream,
# chat_template_kwargs and id_slot at the top level; its own fields go under extra_params.


async def test_the_engine_receives_the_harness_request_plus_governor_and_sampler_defaults(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(message_stream(["ok"]))
    tools = [{"name": "read_file", "description": "Read a file.", "input_schema": {"type": "object"}}]
    harness = {
        "model": "qwen3.8-passthrough",
        # Room for the level's whole budget and the answer, so the budget isn't shrunk.
        "max_tokens": 16384,
        "system": [{"type": "text", "text": "You are a coding agent."}],
        "messages": MESSAGES,
        "tools": tools,
        "stream": True,
        "metadata": {"user_id": "u1"},
        "extra_params": {"seed": 7},
    }

    await proxy.post("/v1/messages", json=harness)

    [sent] = engine.requests
    assert sent == {
        **harness,
        "model": "qwen3.8-27b",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"reasoning_effort": "medium"},
        "extra_params": {
            "seed": 7,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            # Streamed: the engine may think on while the proxy waits for a line end.
            "reasoning_budget_tokens": 4096 + 200,
            "reasoning_budget_message": BUDGET_MESSAGE,
            "reasoning_control": True,
        },
    }


async def test_sampler_values_set_by_the_harness_override_defaults(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(MESSAGE)

    await proxy.post(
        "/v1/messages",
        json={
            "model": "qwen3.8-passthrough",
            "max_tokens": 64,
            "messages": MESSAGES,
            "temperature": 0.2,
            "top_k": None,
            "extra_params": {"min_p": 0.05},
        },
    )

    [sent] = engine.requests
    assert sent["temperature"] == 0.2
    assert sent["top_k"] == 20  # null counts as unset
    assert sent["extra_params"]["min_p"] == 0.05


@pytest.mark.parametrize(
    ("override", "budget"),
    [
        ({"reasoning_effort": "low"}, 1024),
        ({"reasoning_effort": "high"}, 12288),
        ({"output_config": {"effort": "low"}}, 1024),
        ({"output_config": {"effort": "max"}}, 12288),
        # reasoning_effort takes precedence over Anthropic's own effort field.
        ({"reasoning_effort": "high", "output_config": {"effort": "low"}}, 12288),
    ],
)
async def test_harness_thinking_level_overrides_the_profile_default(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, override: dict[str, Any], budget: int
) -> None:
    engine.reply_json(MESSAGE)

    await proxy.post(
        # A cap with room for every level's whole budget, so none is shrunk.
        "/v1/messages", json={"model": "qwen3.8-passthrough", "max_tokens": 32000, "messages": MESSAGES, **override}
    )

    [sent] = engine.requests
    assert sent["extra_params"]["reasoning_budget_tokens"] == budget
    # Forwarded, these would become the engine's own budget or reasoning_effort.
    assert "reasoning_effort" not in sent
    assert "output_config" not in sent


@pytest.mark.parametrize(
    ("override", "template_effort"),
    [
        ({"reasoning_effort": "low"}, "low"),
        ({"output_config": {"effort": "medium"}}, "medium"),
        ({"thinking": {"type": "enabled", "budget_tokens": 10000}}, "xhigh"),
    ],
)
async def test_a_messages_request_tells_the_model_its_thinking_level_in_its_chat_templates_words(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, override: dict[str, Any], template_effort: str
) -> None:
    engine.reply_json(MESSAGE)

    await proxy.post(
        "/v1/messages",
        json={
            "model": "qwen3.8-passthrough",
            "max_tokens": 32000,
            "messages": MESSAGES,
            "chat_template_kwargs": {"preserve_thinking": True},
            **override,
        },
    )

    [sent] = engine.requests
    # At the top level, where the engine's Messages endpoint reads it.
    assert sent["chat_template_kwargs"] == {"preserve_thinking": True, "reasoning_effort": template_effort}


async def test_thinking_disabled_turns_thinking_off_with_non_thinking_samplers(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(MESSAGE)

    await proxy.post(
        "/v1/messages",
        json={
            "model": "qwen3.8-passthrough",
            "max_tokens": 64,
            "messages": MESSAGES,
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high", "format": {"type": "json_schema"}},
        },
    )

    [sent] = engine.requests
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert (sent["temperature"], sent["top_p"], sent["top_k"]) == (0.7, 0.8, 20)
    assert sent["extra_params"] == {"min_p": 0.0, "presence_penalty": 1.5}
    assert "thinking" not in sent
    # Only the effort is consumed; the rest of output_config reaches the engine.
    assert sent["output_config"] == {"format": {"type": "json_schema"}}


@pytest.mark.parametrize(
    ("requested", "budget"),
    # The smallest level (low 1024, medium 4096, high 12288) that covers the request, capped at high.
    [(500, 1024), (1024, 1024), (2000, 4096), (31999, 12288)],
)
async def test_a_thinking_budget_picks_the_smallest_level_that_covers_it(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, requested: int, budget: int
) -> None:
    engine.reply_json(MESSAGE)

    await proxy.post(
        "/v1/messages",
        json={
            "model": "qwen3.8-passthrough",
            # Anthropic requires budget_tokens < max_tokens; this leaves every level's budget whole.
            "max_tokens": 32000,
            "messages": MESSAGES,
            "thinking": {"type": "enabled", "budget_tokens": requested},
            "output_config": {"effort": "low"},  # the more specific budget wins
        },
    )

    [sent] = engine.requests
    assert sent["extra_params"]["reasoning_budget_tokens"] == budget
    assert "thinking" not in sent


async def test_unknown_effort_gets_an_anthropic_invalid_request_error(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    response = await proxy.post(
        "/v1/messages",
        json={"model": "qwen3.8-passthrough", "max_tokens": 64, "messages": MESSAGES, "output_config": {"effort": "huge"}},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert "output_config.effort" in body["error"]["message"]
    assert engine.requests == []


async def test_looping_reasoning_in_a_messages_stream_triggers_one_stop_thinking_call(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(message_stream(LOOPING, message_id="chatcmpl-loop"))

    response = await proxy.post(
        "/v1/messages",
        json={"model": "qwen3.8-passthrough", "max_tokens": 1024, "messages": MESSAGES, "stream": True},
    )

    # The engine's one control endpoint finds the generation by the id in message_start.
    assert engine.control_calls == [{"id": "chatcmpl-loop", "action": "reasoning_end"}]
    assert b"input_json_delta" in response.content


async def test_varied_reasoning_in_a_messages_stream_never_triggers_the_stop_thinking_call(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(message_stream(VARIED))

    await proxy.post(
        "/v1/messages",
        json={"model": "qwen3.8-passthrough", "max_tokens": 1024, "messages": MESSAGES, "stream": True},
    )

    assert engine.control_calls == []


async def test_reaching_the_budget_is_logged_for_streamed_and_whole_messages(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(message_stream([*VARIED[:3], BUDGET_MESSAGE[:40], BUDGET_MESSAGE[40:]], message_id="m-1"))
    whole = {**MESSAGE, "id": "m-2", "content": [{"type": "thinking", "thinking": "Hmm." + BUDGET_MESSAGE}]}
    engine.reply_json(whole)
    caplog.set_level(logging.INFO, logger="localllmax")

    request = {"model": "qwen3.8-passthrough", "max_tokens": 1024, "messages": MESSAGES}
    await proxy.post("/v1/messages", json={**request, "stream": True})
    await proxy.post("/v1/messages", json=request)

    budget_logs = [r.getMessage() for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert len(budget_logs) == 2
    assert "completion=m-1" in budget_logs[0]
    assert "completion=m-2" in budget_logs[1]


@pytest.mark.parametrize("stream", [False, True])
async def test_oversized_request_gets_an_anthropic_context_length_error(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, stream: bool
) -> None:
    # llama-server answers an oversized Messages request with its OpenAI-style overflow error.
    engine.reply_json(ENGINE_OVERFLOW, status=400)

    response = await proxy.post(
        "/v1/messages",
        json={"model": "qwen3.8-passthrough", "max_tokens": 1024, "messages": MESSAGES, "stream": stream},
    )

    assert response.status_code == 400
    # Anthropic's own wording, which Claude-Code-style harnesses match on before compacting.
    assert response.json() == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "prompt is too long: 70120 tokens > 65536 maximum"},
    }


async def test_unknown_model_gets_an_anthropic_not_found_error(proxy: httpx.AsyncClient) -> None:
    response = await proxy.post(
        "/v1/messages", json={"model": "claude-sonnet", "max_tokens": 64, "messages": MESSAGES}
    )

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["type"] == "not_found_error"
    assert "qwen3.8-passthrough" in body["error"]["message"]


async def test_unreachable_engine_gets_an_anthropic_api_error(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with make_proxy(tmp_path, httpx.MockTransport(refuse)) as proxy:
        response = await proxy.post(
            "/v1/messages", json={"model": "qwen3.8-passthrough", "max_tokens": 64, "messages": MESSAGES}
        )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "api_error"


async def test_a_managed_profile_is_not_offered_on_messages(tmp_path: Path, engine: FakeLlamaServer) -> None:
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=MANAGED_CONFIG) as proxy:
        response = await proxy.post(
            "/v1/messages", json={"model": "qwen3.8-managed", "max_tokens": 64, "messages": MESSAGES}
        )
        models_offered_when_unknown = await proxy.post(
            "/v1/messages", json={"model": "nope", "max_tokens": 64, "messages": MESSAGES}
        )

    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "managed" in message
    assert "/v1/chat/completions" in message
    assert engine.requests == []
    assert "qwen3.8-managed" not in models_offered_when_unknown.json()["error"]["message"]


async def test_token_counts_are_logged_for_streamed_and_whole_messages(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(message_stream(["ok"], message_id="m-s"))
    engine.reply_json({**MESSAGE, "id": "m-w", "usage": {"cache_read_input_tokens": 500, "input_tokens": 12, "output_tokens": 9}})
    caplog.set_level(logging.INFO, logger="localllmax")

    request = {"model": "qwen3.8-passthrough", "max_tokens": 1024, "messages": MESSAGES}
    await proxy.post("/v1/messages", json={**request, "stream": True})
    await proxy.post("/v1/messages", json=request)

    [streamed, whole] = [r.getMessage() for r in caplog.records if "prompt_tokens=" in r.getMessage()]
    # Anthropic's input_tokens excludes cache reads, so the prompt is the two together.
    assert "completion=m-s prompt_tokens=320 cached_tokens=300 processed_tokens=20 completion_tokens=42" in streamed
    assert "completion=m-w prompt_tokens=512 cached_tokens=500 processed_tokens=12 completion_tokens=9" in whole


@pytest.mark.parametrize("stream", [False, True])
async def test_the_level_a_thinking_budget_picks_shrinks_to_leave_room_for_the_answer(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, stream: bool
) -> None:
    if stream:
        engine.reply_stream(message_stream(["ok"]))
    else:
        engine.reply_json(MESSAGE)

    await proxy.post(
        "/v1/messages",
        json={
            "model": "qwen3.8-passthrough",
            "max_tokens": 8192,
            "messages": MESSAGES,
            "thinking": {"type": "enabled", "budget_tokens": 8000},  # picks high (12288)
            "stream": stream,
        },
    )

    [sent] = engine.requests
    # Half of the 8192 cap is kept for the answer.
    assert sent["extra_params"]["reasoning_budget_tokens"] == 4096
    assert sent["max_tokens"] == 8192


async def test_the_usage_log_line_shows_the_output_cap_and_stop_reason_for_streamed_and_whole_messages(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(message_stream(["ok"], message_id="m-s"))
    engine.reply_json({**MESSAGE, "id": "m-w", "stop_reason": "end_turn"})
    caplog.set_level(logging.INFO, logger="localllmax")

    request = {"model": "qwen3.8-passthrough", "max_tokens": 1024, "messages": MESSAGES}
    await proxy.post("/v1/messages", json={**request, "stream": True})
    await proxy.post("/v1/messages", json=request)

    [streamed, whole] = [r.getMessage() for r in caplog.records if "completion_tokens=" in r.getMessage()]
    assert "completion=m-s" in streamed
    assert "max_tokens=1024 finish_reason=tool_use" in streamed
    assert "completion=m-w" in whole
    assert "max_tokens=1024 finish_reason=end_turn" in whole


async def test_a_message_that_ends_on_the_output_cap_logs_a_warning_for_streamed_and_whole_messages(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(message_stream(FIVE_TOKEN_REASONING, message_id="m-s", stop_reason="max_tokens"))
    engine.reply_json({**MESSAGE, "id": "m-w", "stop_reason": "max_tokens"})
    caplog.set_level(logging.INFO, logger="localllmax")

    request = {"model": "qwen3.8-passthrough", "max_tokens": 2048, "messages": MESSAGES}
    await proxy.post("/v1/messages", json={**request, "stream": True})
    await proxy.post("/v1/messages", json=request)

    [streamed, whole] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "completion=m-s max_tokens=2048 thinking_tokens=5" in streamed
    assert "completion=m-w max_tokens=2048 thinking_tokens=4" in whole


async def test_an_invalid_thinking_budget_gets_an_anthropic_invalid_request_error(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    response = await proxy.post(
        "/v1/messages",
        json={
            "model": "qwen3.8-passthrough",
            "max_tokens": 64,
            "messages": MESSAGES,
            "thinking": {"type": "enabled", "budget_tokens": "lots"},
        },
    )

    assert response.status_code == 400
    assert "thinking.budget_tokens" in response.json()["error"]["message"]
    assert engine.requests == []
