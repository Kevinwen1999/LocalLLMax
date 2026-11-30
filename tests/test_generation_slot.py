"""Requests queued behind the one generation the main server runs at a time are logged, so a
queued request doesn't look like a hung one."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from localllmax.slot import SLOT_TAKEN_LOG, SLOT_WAIT_ENDED_LOG
from tests.conftest import BASE_CONFIG, make_proxy
from tests.fakes import sse
from tests.test_passthrough import COMPLETION, MESSAGES, STREAM

# A second passthrough profile, so the log lines can tell the waiting request from the holder.
TWO_PROFILES_CONFIG = BASE_CONFIG + """
[profiles."qwen3.8-other"]
kind = "passthrough"
upstream = "main"
upstream_model = "qwen3.8-27b"
"""


class HeldEngine:
    """An engine whose first reply is held open until `release` is set: a stream after its first
    event, a whole reply before it's sent. `holding` is set once the proxy is waiting on it.
    (The fake llama-server can't do this: its transport hands the proxy a stream all at once.)"""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.holding = asyncio.Event()
        self.requests = 0
        self.transport = httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        held = self.requests == 1
        if json.loads(request.content).get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(self, held))
        if held:
            self.holding.set()
            await self.release.wait()
        return httpx.Response(200, json=COMPLETION)


class _Stream(httpx.AsyncByteStream):
    def __init__(self, engine: HeldEngine, held: bool) -> None:
        self._engine = engine
        self._held = held

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i, event in enumerate(STREAM):
            yield sse(event)
            # Runs once the proxy has relayed the first event and asks for the next.
            if i == 0 and self._held:
                self._engine.holding.set()
                await self._engine.release.wait()
        yield b"data: [DONE]\n\n"


def chat(model: str, *, stream: bool = False) -> dict[str, object]:
    return {"model": model, "messages": MESSAGES, "stream": stream}


def slot_lines(caplog: pytest.LogCaptureFixture, what: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(what)]


async def test_a_request_behind_a_generation_logs_that_it_is_waiting_and_for_how_long(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_proxy(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as proxy:
        first = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True)))
        await engine.holding.wait()
        second = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-other")))
        await asyncio.sleep(0.2)

        # Logged as soon as the second request queues, while the first is still generating.
        [waiting] = slot_lines(caplog, SLOT_TAKEN_LOG)
        assert "profile=qwen3.8-other holder_profile=qwen3.8-passthrough holder_completion=chatcmpl-2" in waiting
        assert slot_lines(caplog, SLOT_WAIT_ENDED_LOG) == []

        engine.release.set()
        responses = await asyncio.gather(first, second)

    assert [r.status_code for r in responses] == [200, 200]
    [waited] = slot_lines(caplog, SLOT_WAIT_ENDED_LOG)
    assert "profile=qwen3.8-other" in waited
    seconds = float(waited.split("waited_seconds=")[1].split()[0])
    assert 0.2 <= seconds < 2


async def test_a_holder_whose_completion_is_not_named_yet_is_logged_as_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_proxy(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as proxy:
        # A whole reply names its completion only when it arrives.
        first = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough")))
        await engine.holding.wait()
        second = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-other")))
        await asyncio.sleep(0.05)
        engine.release.set()
        await asyncio.gather(first, second)

    [waiting] = slot_lines(caplog, SLOT_TAKEN_LOG)
    assert "holder_profile=qwen3.8-passthrough holder_completion=none" in waiting


async def test_requests_that_find_the_slot_free_log_nothing_about_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    engine.release.set()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_proxy(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as proxy:
        for model, stream in [("qwen3.8-passthrough", True), ("qwen3.8-other", False), ("qwen3.8-other", True)]:
            response = await proxy.post("/v1/chat/completions", json=chat(model, stream=stream))
            assert response.status_code == 200

    assert slot_lines(caplog, SLOT_TAKEN_LOG) == []
    assert slot_lines(caplog, SLOT_WAIT_ENDED_LOG) == []


async def test_a_request_given_up_while_waiting_leaves_the_slot_free_and_never_gets_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_proxy(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as proxy:
        first = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True)))
        await engine.holding.wait()
        # The harness disconnects while its request is queued.
        gone = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-other")))
        await asyncio.sleep(0.05)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone

        engine.release.set()
        assert (await first).status_code == 200
        # The slot is free: a later request isn't stuck behind the one that gave up.
        later = await asyncio.wait_for(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough")), timeout=2)

    assert later.status_code == 200
    assert engine.requests == 2
    assert slot_lines(caplog, SLOT_WAIT_ENDED_LOG) == []
