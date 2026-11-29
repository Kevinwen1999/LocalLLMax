from __future__ import annotations

from typing import Any

import httpx
import pytest

from tests.fakes import FakeLlamaServer

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Here are all my files: ..."}]

# What llama-server b12835 returns when the prompt doesn't fit (captured from the real server).
ENGINE_OVERFLOW: dict[str, Any] = {
    "error": {
        "code": 400,
        "message": "request (70120 tokens) exceeds the available context size (65536 tokens), try increasing it",
        "type": "exceed_context_size_error",
        "n_prompt_tokens": 70120,
        "n_ctx": 65536,
    }
}


@pytest.mark.parametrize("stream", [False, True])
async def test_oversized_request_gets_the_standard_context_length_error(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, stream: bool
) -> None:
    engine.reply_json(ENGINE_OVERFLOW, status=400)

    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": stream},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "context_length_exceeded"
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "messages"
    # Harnesses that match on OpenAI's wording (e.g. "maximum context length") recognise it too.
    assert "maximum context length is 65536 tokens" in error["message"]
    assert "resulted in 70120 tokens" in error["message"]


async def test_the_oversized_request_reached_the_engine_untrimmed(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(ENGINE_OVERFLOW, status=400)

    await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert sent["messages"] == MESSAGES


async def test_other_engine_errors_pass_through_unchanged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    other = {"error": {"code": 400, "message": "invalid tool definition", "type": "invalid_request_error"}}
    engine.reply_json(other, status=400)

    response = await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    assert response.status_code == 400
    assert response.json() == other


async def test_an_overflow_error_without_counts_passes_through_unchanged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    bare = {"error": {"code": 400, "message": "too long", "type": "exceed_context_size_error"}}
    engine.reply_json(bare, status=400)

    response = await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    assert response.status_code == 400
    assert response.json() == bare
