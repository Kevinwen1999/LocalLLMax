"""Where a streamed reply's thinking ends when its reasoning budget runs out: at the first line end
once the budget is spent (on a real engine, or a token or two past it: the fake engine streams a
fixed reply, so what gets past is whatever the test puts there), or, with none within
`line_end_wait_tokens`, where the engine cuts it."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import BASE_CONFIG, make_proxy
from tests.conversations import engine_event
from tests.fakes import FakeLlamaServer
from tests.samples import BUDGET_MESSAGE

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Why is the sky blue?"}]

# A low level of ten tokens: ten words to the fake engine's tokenizer. A budget the output cap
# shrinks may go below the usual floor, so a small cap can leave it all of ten.
CONFIG = BASE_CONFIG + "\n[thinking]\nmin_budget_tokens = 1\n\n[thinking.levels]\nlow = 10\n"
NO_WAIT_CONFIG = CONFIG.replace("min_budget_tokens = 1\n", "min_budget_tokens = 1\nline_end_wait_tokens = 0\n")


def numbered_words(start: int, stop: int) -> str:
    return " ".join(f"w{k}" for k in range(start, stop + 1))


async def ask(
    tmp_path: Path,
    engine: FakeLlamaServer,
    reasoning: str,
    *,
    config: str = CONFIG,
    stream: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    """A request at the low level whose reply thinks `reasoning`, streamed a token (a word, to the
    fake engine) per event; the request the engine got."""
    if stream:
        engine.reply_stream([
            *(engine_event({"reasoning_content": token}) for token in re.findall(r"\S+\s*", reasoning)),
            engine_event({"content": "Rayleigh scattering."}),
            engine_event(finish="stop"),
        ])
    else:
        engine.reply_json({"id": "chatcmpl-whole", "object": "chat.completion", "choices": []})
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app()), config=config) as proxy:
        response = await proxy.post(
            "/v1/chat/completions",
            json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": "low", "stream": stream, **extra},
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

    assert engine.control_calls == [{"id": "chatcmpl-r1", "action": "reasoning_end"}]


async def test_with_no_line_end_past_the_budget_the_engine_cuts_the_thinking_at_its_limit(
    tmp_path: Path, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")
    # A line ends inside the budget only; 200 tokens past it the engine writes the budget message.
    sent = await ask(tmp_path, engine, f"{numbered_words(1, 6)}\n{numbered_words(7, 210)}{BUDGET_MESSAGE}")

    assert sent["reasoning_budget_tokens"] == 10 + 200
    assert engine.control_calls == []
    [logged] = [r.getMessage() for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert logged.endswith("cut=engine")


async def test_thinking_ended_at_a_line_end_is_logged_once_as_cut_there(
    tmp_path: Path, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")
    # The engine writes the budget message after the line end the proxy ended the thinking at.
    await ask(tmp_path, engine, f"{numbered_words(1, 12)}\n{BUDGET_MESSAGE}")

    [logged] = [r.getMessage() for r in caplog.records if "thinking budget reached" in r.getMessage()]
    # Right at the line end: nothing got past it.
    assert re.search(r" cut=line_end control_ms=\d+ past_line_end=''$", logged)


async def test_a_line_end_cut_logs_the_reasoning_that_got_past_the_line_end_and_the_control_call_s_time(
    tmp_path: Path, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")
    # A token the engine decoded while the proxy's call to end the thinking was on its way.
    await ask(tmp_path, engine, f"{numbered_words(1, 12)}\nw13 {BUDGET_MESSAGE}")

    [logged] = [r.getMessage() for r in caplog.records if "thinking budget reached" in r.getMessage()]
    # The token, not the space the budget message starts with.
    assert re.search(r" cut=line_end control_ms=\d+ past_line_end='w13 '$", logged)


async def test_thinking_the_engine_won_t_end_at_a_line_end_is_logged_as_cut_by_the_engine(
    tmp_path: Path, engine: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")
    engine.control_live = False  # it answers HTTP 200 with success false

    await ask(tmp_path, engine, f"{numbered_words(1, 12)}\n{numbered_words(13, 14)}\n{BUDGET_MESSAGE}")

    assert len(engine.control_calls) == 1  # not asked again at the next line end
    assert any("engine refused to end thinking" in r.getMessage() for r in caplog.records)
    [logged] = [r.getMessage() for r in caplog.records if "thinking budget reached" in r.getMessage()]
    assert logged.endswith("cut=engine")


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
    sent = await ask(tmp_path, engine, "", stream=False)

    assert sent["reasoning_budget_tokens"] == 10


@pytest.mark.parametrize("stream", [True, False])
async def test_with_no_line_end_wait_configured_thinking_is_cut_at_the_budget(
    tmp_path: Path, engine: FakeLlamaServer, stream: bool
) -> None:
    sent = await ask(tmp_path, engine, f"{numbered_words(1, 12)}\n", config=NO_WAIT_CONFIG, stream=stream)

    assert sent["reasoning_budget_tokens"] == 10
    assert engine.control_calls == []
