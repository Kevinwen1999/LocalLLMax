"""Where a streamed reply's thinking ends when its reasoning budget runs out: at the first line end
once the budget is spent, or, with none within `line_end_wait_tokens`, where the engine cuts it."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import BASE_CONFIG, make_proxy
from tests.fakes import FakeLlamaServer
from tests.samples import BUDGET_MESSAGE

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Why is the sky blue?"}]

# A low level of ten tokens: ten words to the fake engine's tokenizer. A budget the output cap
# shrinks may go below the usual floor, so a small cap can leave it all of ten.
CONFIG = BASE_CONFIG + "\n[thinking]\nmin_budget_tokens = 1\n\n[thinking.levels]\nlow = 10\n"


def streamed(reasoning: str, completion_id: str = "chatcmpl-land") -> list[dict[str, Any]]:
    """The engine's stream of this reasoning, a token (a word, to the fake engine) per event."""

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    return [
        chunk({"role": "assistant", "content": None}),
        *(chunk({"reasoning_content": token}) for token in re.findall(r"\S+\s*", reasoning)),
        chunk({"content": "Rayleigh scattering."}),
        chunk({}, "stop"),
    ]


def numbered_words(start: int, stop: int) -> str:
    return " ".join(f"w{k}" for k in range(start, stop + 1))


async def ask(
    tmp_path: Path, engine: FakeLlamaServer, reasoning: str, config: str = CONFIG, **extra: Any
) -> dict[str, Any]:
    """A streamed request at the low level; the request the engine got."""
    engine.reply_stream(streamed(reasoning))
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        response = await proxy.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3.8-passthrough",
                "messages": MESSAGES,
                "reasoning_effort": "low",
                "stream": True,
                **extra,
            },
        )
    assert response.status_code == 200
    [sent] = engine.requests
    return sent


async def test_the_engine_may_think_past_the_budget_while_the_proxy_waits_for_a_line_end(
    tmp_path: Path, engine: FakeLlamaServer
) -> None:
    sent = await ask(tmp_path, engine, numbered_words(1, 4))

    assert sent["reasoning_budget_tokens"] == 10 + 200


async def test_thinking_ends_at_the_first_line_end_once_the_budget_is_spent(
    tmp_path: Path, engine: FakeLlamaServer
) -> None:
    # A line ends at six tokens, inside the budget; the next ends at twelve, past it.
    await ask(tmp_path, engine, f"{numbered_words(1, 6)}\n{numbered_words(7, 12)}\n{numbered_words(13, 14)}\n")

    assert engine.control_calls == [{"id": "chatcmpl-land", "action": "reasoning_end"}]


async def test_a_line_end_inside_the_budget_doesn_t_end_thinking(tmp_path: Path, engine: FakeLlamaServer) -> None:
    # Past the budget no line ends, so the engine's own cut, 200 tokens on, ends the thinking.
    await ask(tmp_path, engine, f"{numbered_words(1, 6)}\n{numbered_words(7, 30)}")

    assert engine.control_calls == []


@pytest.mark.parametrize(
    ("cap", "engine_budget"),
    [
        # The answer keeps 1029 of 2058: room for the budget and all 200 tokens of waiting.
        (2058, 10 + 200),
        # The answer keeps 1024 of 1134, leaving 110 for thinking: 100 tokens of waiting.
        (1134, 110),
        # The answer keeps 1024 of 1034: thinking has only its budget, so the engine cuts there.
        (1034, 10),
    ],
)
async def test_waiting_for_a_line_end_never_takes_from_the_answer_room(
    tmp_path: Path, engine: FakeLlamaServer, cap: int, engine_budget: int
) -> None:
    sent = await ask(tmp_path, engine, numbered_words(1, 4), max_tokens=cap)

    assert sent["reasoning_budget_tokens"] == engine_budget
    assert sent["max_tokens"] == cap


async def test_a_reply_that_isn_t_streamed_is_cut_at_the_budget(tmp_path: Path, engine: FakeLlamaServer) -> None:
    # Its thinking can only be ended by the engine: the proxy reads nothing until the reply is whole.
    engine.reply_json({"id": "chatcmpl-whole", "object": "chat.completion", "choices": []})
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=CONFIG) as proxy:
        await proxy.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": "low"},
        )

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == 10


@pytest.mark.parametrize(
    ("reasoning", "cut"),
    [
        # Either way the engine writes the budget message into the thinking where it ends: after
        # the line end the proxy ended it at, or 200 tokens past the budget.
        (f"{numbered_words(1, 12)}\n{BUDGET_MESSAGE}", "line_end"),
        (f"{numbered_words(1, 210)}{BUDGET_MESSAGE}", "engine"),
    ],
)
async def test_a_cut_is_logged_once_as_landing_at_a_line_end_or_at_the_engine_s_limit(
    tmp_path: Path, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture, reasoning: str, cut: str
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")

    await ask(tmp_path, engine, reasoning)

    [logged] = [r.getMessage() for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert f"cut={cut}" in logged


@pytest.mark.parametrize("stream", [True, False])
async def test_with_no_line_end_wait_configured_thinking_is_cut_at_the_budget(
    tmp_path: Path, engine: FakeLlamaServer, stream: bool
) -> None:
    config = CONFIG.replace("min_budget_tokens = 1\n", "min_budget_tokens = 1\nline_end_wait_tokens = 0\n")
    if stream:
        engine.reply_stream(streamed(f"{numbered_words(1, 12)}\n"))
    else:
        engine.reply_json({"id": "chatcmpl-whole", "object": "chat.completion", "choices": []})
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        await proxy.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": "low", "stream": stream},
        )

    [sent] = engine.requests
    assert sent["reasoning_budget_tokens"] == 10
    assert engine.control_calls == []
