from __future__ import annotations

import asyncio
import dataclasses
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from localllmax.config import load_config
from tests.conftest import make_proxy
from tests.fakes import FakeLlamaServer, parse_sse


def chunk(delta: dict[str, Any], finish_reason: str | None = None, **extra: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-2",
        "object": "chat.completion.chunk",
        "model": "qwen3.8-27b",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        **extra,
    }


STREAM: list[dict[str, Any]] = [
    chunk({"role": "assistant", "content": None}),
    chunk({"reasoning_content": "Need to read "}),
    chunk({"reasoning_content": "the README."}),
    chunk(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_xyz",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": ""},
                }
            ]
        }
    ),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": \"README.md\"}"}}]}),
    chunk(
        {},
        "tool_calls",
        usage={
            "prompt_tokens": 900,
            "completion_tokens": 40,
            "total_tokens": 940,
            "prompt_tokens_details": {"cached_tokens": 850},
        },
        timings={"cache_n": 850, "prompt_n": 50},
    ),
]

MESSAGES: list[dict[str, Any]] = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "List the files."},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "I should call the tool.",
        "tool_calls": [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "list_files", "arguments": "{\"path\": \".\"}"},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_abc", "content": "README.md\nsrc/"},
]

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]

COMPLETION: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "qwen3.8-27b",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "There is a README and a src folder.",
                "reasoning_content": "The tool listed two entries.",
            },
        }
    ],
    "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
}


async def test_non_streamed_request_reaches_engine_unchanged_and_returns_its_reply(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)

    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "tools": TOOLS},
    )

    assert response.status_code == 200
    assert response.json() == COMPLETION
    # Only the model name (mapped to the engine's), sampler defaults and the thinking
    # governor's reasoning budget and level differ from what was sent.
    assert engine.requests == [
        {
            "model": "qwen3.8-27b",
            "messages": MESSAGES,
            "tools": TOOLS,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "reasoning_budget_tokens": 4096,
            "reasoning_budget_message": (
                " Considering the limited time by the user, I have to give the solution"
                " based on the thinking directly now."
            ),
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        }
    ]


async def test_null_sampler_values_from_harness_do_not_erase_defaults(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "min_p": None, "temperature": None},
    )

    [sent] = engine.requests
    assert sent["min_p"] == 0.0
    assert sent["temperature"] == 1.0


@pytest.mark.parametrize(
    "content",
    [b"not json", b'{"model": ["qwen3.8-passthrough"], "messages": []}', b"[1, 2]"],
)
async def test_malformed_request_gets_an_invalid_request_error(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, content: bytes
) -> None:
    response = await proxy.post(
        "/v1/chat/completions", content=content, headers={"content-type": "application/json"}
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert engine.requests == []


async def test_streamed_request_returns_engine_events_in_order(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(STREAM)

    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "tools": TOOLS, "stream": True},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.content) == [*STREAM, "[DONE]"]
    [sent] = engine.requests
    assert sent["stream"] is True
    assert sent["messages"] == MESSAGES


async def test_qwen_thinking_sampler_defaults_are_sent_when_harness_sets_none(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert {k: sent[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")} == {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
    }


async def test_sampler_values_set_by_harness_override_defaults(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "temperature": 0.2, "min_p": 0.1},
    )

    [sent] = engine.requests
    assert sent["temperature"] == 0.2
    assert sent["min_p"] == 0.1
    assert sent["top_p"] == 0.95


async def test_unknown_model_name_is_rejected_with_the_valid_names(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    response = await proxy.post(
        "/v1/chat/completions", json={"model": "qwen3.8-passtrough", "messages": MESSAGES}
    )

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert "qwen3.8-passthrough" in error["message"]
    assert engine.requests == []


async def test_concurrent_requests_never_generate_at_the_same_time(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(STREAM, delay=0.02)
    engine.reply_json(COMPLETION, delay=0.05)
    engine.reply_stream(STREAM, delay=0.02)

    responses = await asyncio.gather(
        *(
            proxy.post(
                "/v1/chat/completions",
                json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": stream},
            )
            for stream in (True, False, True)
        )
    )

    assert [r.status_code for r in responses] == [200, 200, 200]
    assert len(engine.requests) == 3
    assert engine.max_in_flight == 1


async def test_streamed_reply_logs_prompt_and_cached_token_counts(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(STREAM)
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert (
        "profile=qwen3.8-passthrough completion=chatcmpl-2 prompt_tokens=900 cached_tokens=850"
        " processed_tokens=50 completion_tokens=40"
    ) in caplog.text


async def test_non_streamed_reply_logs_prompt_and_cached_token_counts(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_json(
        {
            **COMPLETION,
            "usage": {**COMPLETION["usage"], "prompt_tokens_details": {"cached_tokens": 100}},
            "timings": {"cache_n": 100, "prompt_n": 20},
        }
    )
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    assert (
        "profile=qwen3.8-passthrough completion=chatcmpl-1 prompt_tokens=120 cached_tokens=100"
        " processed_tokens=20 completion_tokens=12"
    ) in caplog.text


async def test_streamed_reply_with_only_engine_timings_still_logs_token_counts(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream([*STREAM[:-1], chunk({}, "stop", timings={"cache_n": 700, "prompt_n": 30, "predicted_n": 25})])
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert (
        "profile=qwen3.8-passthrough completion=chatcmpl-2 prompt_tokens=730 cached_tokens=700"
        " processed_tokens=30 completion_tokens=25"
    ) in caplog.text


@pytest.mark.parametrize(
    ("cap_fields", "logged_cap"),
    [
        ({"max_tokens": 8192}, "max_tokens=8192"),
        ({"max_completion_tokens": 4096}, "max_tokens=4096"),
        # The engine stops at whichever limit comes first.
        ({"max_tokens": 8192, "max_completion_tokens": 2048}, "max_tokens=2048"),
        ({}, "max_tokens=none"),
    ],
)
async def test_the_usage_log_line_shows_the_output_cap_and_finish_reason(
    proxy: httpx.AsyncClient,
    engine: FakeLlamaServer,
    caplog: pytest.LogCaptureFixture,
    cap_fields: dict[str, int],
    logged_cap: str,
) -> None:
    engine.reply_stream(STREAM)
    engine.reply_json(COMPLETION)
    caplog.set_level(logging.INFO, logger="localllmax")

    request = {"model": "qwen3.8-passthrough", "messages": MESSAGES, **cap_fields}
    await proxy.post("/v1/chat/completions", json={**request, "stream": True})
    await proxy.post("/v1/chat/completions", json=request)

    [streamed, whole] = [r.getMessage() for r in caplog.records if "completion_tokens=" in r.getMessage()]
    assert f"completion_tokens=40 {logged_cap} finish_reason=tool_calls" in streamed
    assert f"completion_tokens=12 {logged_cap} finish_reason=stop" in whole


@pytest.mark.parametrize("stream", [False, True])
async def test_unreachable_engine_returns_a_bad_gateway_error(tmp_path: Path, stream: bool) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with make_proxy(tmp_path, httpx.MockTransport(refuse)) as proxy:
        response = await proxy.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": stream},
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "upstream_unavailable"

        # The generation slot was released: a later request is not stuck behind the failed one.
        retry = await asyncio.wait_for(
            proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES}),
            timeout=2,
        )
        assert retry.status_code == 502


async def test_models_lists_configured_profile_names(proxy: httpx.AsyncClient) -> None:
    response = await proxy.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["qwen3.8-passthrough"]


ANTHROPIC_REPLY: dict[str, Any] = {
    "id": "chatcmpl-9",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "Hello."}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 3, "output_tokens": 2},
}


async def test_the_shipped_passthrough_profile_with_thinking_off_answers_without_thinking_and_records_nothing(
    tmp_path: Path, engine: FakeLlamaServer
) -> None:
    # For a harness's own small requests (opencode's session titles): quick, and never stored.
    shipped = load_config(Path(__file__).parents[1] / "localllmax.toml")
    config = dataclasses.replace(shipped, store_path=tmp_path / "localllmax.db")
    engine.reply_json(COMPLETION)
    engine.reply_json(ANTHROPIC_REPLY)

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        models = [m["id"] for m in (await proxy.get("/v1/models")).json()["data"]]
        response = await proxy.post(
            "/v1/chat/completions", json={"model": "qwen3.8-passthrough-fast", "messages": MESSAGES}
        )
        # Offered on the Messages API too, like any passthrough profile.
        on_messages = await proxy.post(
            "/v1/messages",
            json={"model": "qwen3.8-passthrough-fast", "max_tokens": 64, "messages": [{"role": "user", "content": "Hi"}]},
        )
        conversations = (await proxy.get("/admin/conversations")).json()["conversations"]

    assert "qwen3.8-passthrough-fast" in models
    assert response.status_code == 200
    assert on_messages.status_code == 200
    assert engine.paths == ["/v1/chat/completions", "/v1/messages"]
    sent = engine.requests[0]
    assert sent["messages"] == MESSAGES
    assert sent["chat_template_kwargs"]["enable_thinking"] is False
    assert "reasoning_budget_tokens" not in sent
    # Qwen's non-thinking sampler values.
    assert (sent["temperature"], sent["top_p"], sent["presence_penalty"]) == (0.7, 0.8, 1.5)
    assert conversations == []
