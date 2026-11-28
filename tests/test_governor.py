from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import BASE_CONFIG, make_proxy
from tests.fakes import FakeLlamaServer, parse_sse

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Why is the sky blue?"}]

COMPLETION: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Rayleigh scattering."}}
    ],
}

# A leading space and no trailing newline, so the forced message tokenizes the same as the
# re-rendered history and the next turn stays cached (runtime eval, 2026-11-28).
BUDGET_MESSAGE = (
    " Considering the limited time by the user, I have to give the solution based on the thinking directly now."
)


async def test_profile_default_thinking_level_is_sent_as_a_reasoning_budget(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == 4096
    assert sent["reasoning_budget_message"] == BUDGET_MESSAGE


@pytest.mark.parametrize(
    ("reasoning_effort", "budget"), [("low", 1024), ("medium", 4096), ("high", 12288), ("xhigh", 12288)]
)
async def test_harness_reasoning_effort_overrides_the_profile_level(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, reasoning_effort: str, budget: int
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": reasoning_effort},
    )

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == budget
    # The Qwen3.8 template rejects most effort values and writes the rest into the system
    # message, so the level travels only as a budget.
    assert "reasoning_effort" not in sent


@pytest.mark.parametrize("reasoning_effort", ["none", "minimal"])
async def test_thinking_off_disables_thinking_with_non_thinking_samplers(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, reasoning_effort: str
) -> None:
    engine.reply_json(COMPLETION)

    await proxy.post(
        "/v1/chat/completions",
        json={
            "model": "qwen3.8-passthrough",
            "messages": MESSAGES,
            "reasoning_effort": reasoning_effort,
            "chat_template_kwargs": {"preserve_thinking": True},
        },
    )

    [sent] = engine.requests
    assert sent["chat_template_kwargs"] == {"preserve_thinking": True, "enable_thinking": False}
    assert {k: sent[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")} == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
    }
    assert "reasoning_budget_tokens" not in sent
    assert "reasoning_control" not in sent


async def test_unknown_reasoning_effort_is_rejected(proxy: httpx.AsyncClient, engine: FakeLlamaServer) -> None:
    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": "maximum"},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["param"] == "reasoning_effort"
    assert engine.requests == []


async def test_streamed_thinking_requests_enable_reasoning_control(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream([])

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    [sent] = engine.requests
    assert sent["reasoning_control"] is True


def reasoning_stream(reasoning: list[str], answer: str, completion_id: str) -> list[dict[str, Any]]:
    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    return [
        chunk({"role": "assistant", "content": None}),
        *(chunk({"reasoning_content": r}) for r in reasoning),
        chunk({"content": answer}),
        chunk({}, "stop"),
    ]


LOOPING = ["Let me reconsider the problem again. "] * 15
# Long enough (several thousand characters) to fill the loop detector's window, but never repeating.
VARIED = [
    f"Step {i}: consider how the {w} of light at {i * 7} nm shifts once it meets air molecule {i * 13}. "
    for i, w in enumerate(
        ["colour", "angle", "phase", "intensity", "spectrum", "path", "speed", "density", "scatter", "result"] * 6
    )
]


async def test_looping_reasoning_triggers_one_stop_thinking_call_and_the_answer_still_arrives(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))

    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert engine.control_calls == [{"id": "chatcmpl-loop", "action": "reasoning_end"}]
    contents = [
        e["choices"][0]["delta"].get("content")
        for e in parse_sse(response.content)
        if isinstance(e, dict)
    ]
    assert "Rayleigh scattering." in contents


async def test_varied_reasoning_never_triggers_the_stop_thinking_call(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_stream(reasoning_stream(VARIED, "Rayleigh scattering.", "chatcmpl-ok"))

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert engine.control_calls == []


async def test_loop_intervention_is_logged_with_the_completion_and_reasoning_size(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    [record] = [r for r in caplog.records if "thinking loop" in r.getMessage()]
    message = record.getMessage()
    assert "profile=qwen3.8-passthrough" in message
    assert "completion=chatcmpl-loop" in message
    assert "level=medium" in message
    assert "reasoning_chars=" in message


async def test_reaching_the_budget_in_a_stream_is_logged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    # When the budget runs out, the engine forces the budget message into the reasoning.
    forced = [*VARIED[:3], BUDGET_MESSAGE[:40], BUDGET_MESSAGE[40:]]
    engine.reply_stream(reasoning_stream(forced, "Rayleigh scattering.", "chatcmpl-budget"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    [record] = [r for r in caplog.records if "thinking budget reached" in r.getMessage()]
    message = record.getMessage()
    assert "completion=chatcmpl-budget" in message
    assert "budget_tokens=4096" in message
    assert engine.control_calls == []


async def test_reaching_the_budget_without_streaming_is_logged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    reply = {**COMPLETION, "id": "chatcmpl-budget2"}
    reply["choices"] = [
        {
            **COMPLETION["choices"][0],
            "message": {**COMPLETION["choices"][0]["message"], "reasoning_content": "Thinking." + BUDGET_MESSAGE},
        }
    ]
    engine.reply_json(reply)
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [record] = [r for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert "completion=chatcmpl-budget2" in record.getMessage()


async def test_a_loop_ended_by_the_governor_is_not_also_logged_as_budget_reached(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    # If the engine also writes the budget message when thinking is ended early, that's the
    # governor's doing, not the budget running out.
    engine.reply_stream(reasoning_stream([*LOOPING, BUDGET_MESSAGE], "Rayleigh scattering.", "chatcmpl-loop"))
    caplog.set_level(logging.INFO, logger="localllmax")

    await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    messages = [r.getMessage() for r in caplog.records]
    assert any("thinking loop" in m for m in messages)
    assert not any("thinking budget reached" in m for m in messages)


async def test_a_refused_stop_thinking_call_is_logged(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    engine.control_status = 404
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))
    caplog.set_level(logging.INFO, logger="localllmax")

    response = await proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
    )

    assert response.status_code == 200
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "chatcmpl-loop" in warning.getMessage()
    assert "404" in warning.getMessage()


async def test_loop_detector_settings_come_from_config(tmp_path: Path, engine: FakeLlamaServer) -> None:
    config = BASE_CONFIG + "\n[thinking.loop_detector]\nrepeats = 50\n"
    engine.reply_stream(reasoning_stream(LOOPING, "Rayleigh scattering.", "chatcmpl-loop"))

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True},
        )

    assert engine.control_calls == []


async def test_a_configured_budget_message_is_sent_without_trailing_newlines(
    tmp_path: Path, engine: FakeLlamaServer
) -> None:
    config = BASE_CONFIG + '\n[thinking]\nbudget_message = "Answer now.\\n\\n"\n'
    engine.reply_json(COMPLETION)

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert sent["reasoning_budget_message"] == "Answer now."


async def test_thinking_levels_come_from_config(tmp_path: Path, engine: FakeLlamaServer) -> None:
    config = BASE_CONFIG.replace(
        'upstream_model = "qwen3.8-27b"', 'upstream_model = "qwen3.8-27b"\ndefault_thinking_level = "high"'
    )
    config += '\n[thinking.levels]\nhigh = 9000\n'
    engine.reply_json(COMPLETION)

    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post("/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES})

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == 9000
