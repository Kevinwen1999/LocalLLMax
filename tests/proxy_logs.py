"""The proxy log the evals read, as the proxy writes it: each from a request through the proxy and
the fake engine, its lines formatted as `serve` writes its log file. The evals' parsers are tested
on these and never on a copy of a line, so a change to a line that the evals can no longer read
fails a test (issue #78)."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

import httpx

from localllmax.__main__ import PROXY_LOG_FORMAT
from tests.conftest import BASE_CONFIG, LOW_BUDGET_CONFIG, MANAGED_CONFIG, make_proxy, upstreams
from tests.conversations import ASK, SYSTEM, engine_event, send, thinking_events
from tests.fakes import FakeLlamaServer
from tests.samples import BUDGET_MESSAGE, LOOPING, numbered_words

MESSAGES = [{"role": "user", "content": "Why is the sky blue?"}]


class _LogLines(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.setFormatter(logging.Formatter(PROXY_LOG_FORMAT))
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


async def proxy_log(
    config: str, engine: FakeLlamaServer, request: Callable[[httpx.AsyncClient], Awaitable[httpx.Response]]
) -> str:
    """What the proxy logs, configured with `config` and backed by `engine`, while it serves
    `request`."""
    lines = _LogLines()
    logger = logging.getLogger("localllmax")
    level = logger.level
    logger.addHandler(lines)
    logger.setLevel(logging.INFO)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            async with make_proxy(Path(directory), upstreams(engine, FakeLlamaServer()), config=config) as proxy:
                response = await request(proxy)
        assert response.status_code == 200, response.text
    finally:
        logger.removeHandler(lines)
        logger.setLevel(level)
    return "".join(f"{line}\n" for line in lines.lines)


async def logged_budget_cut(completion_id: str, cut: Literal["line_end", "engine"]) -> str:
    """The proxy log of a streamed reply, `completion_id`, whose thinking the reasoning budget cut:
    at the first line end past it, or by the engine when no line end came within reach."""
    if cut == "line_end":
        reasoning = f"{numbered_words(1, 12)}\n{BUDGET_MESSAGE}"
    else:
        # A line ends inside the budget only; 200 tokens past it the engine writes the budget message.
        reasoning = f"{numbered_words(1, 6)}\n{numbered_words(7, 210)}{BUDGET_MESSAGE}"
    engine = FakeLlamaServer()
    engine.reply_stream(thinking_events(reasoning, "Rayleigh scattering.", completion_id=completion_id))
    return await proxy_log(LOW_BUDGET_CONFIG, engine, lambda proxy: proxy.post(
        "/v1/chat/completions",
        json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "reasoning_effort": "low", "stream": True},
    ))


async def logged_loop_end(completion_id: str) -> str:
    """The proxy log of a streamed reply, `completion_id`, whose thinking the thinking governor
    ended as a loop."""
    engine = FakeLlamaServer()
    engine.reply_stream(thinking_events("".join(LOOPING), "Rayleigh scattering.", completion_id=completion_id))
    return await proxy_log(BASE_CONFIG, engine, lambda proxy: proxy.post(
        "/v1/chat/completions", json={"model": "qwen3.8-passthrough", "messages": MESSAGES, "stream": True}
    ))


async def logged_answer_retry(completion_id: str) -> str:
    """The proxy log of a managed reply, `completion_id`, that was an empty answer and got an
    answer retry."""
    engine = FakeLlamaServer()
    engine.reply_stream([
        engine_event({"reasoning_content": "Need answer: SQLite. Final."}, completion_id=completion_id),
        engine_event(finish="stop", completion_id=completion_id),
    ])
    engine.reply_stream([
        engine_event({"content": "SQLite."}, completion_id="chatcmpl-retry"),
        engine_event(finish="stop", completion_id="chatcmpl-retry"),
    ])
    return await proxy_log(MANAGED_CONFIG, engine, lambda proxy: send(proxy, "conv-1", [SYSTEM, ASK], stream=True))
