"""Requests queued behind the one generation the main server runs at a time are logged, so a
queued request doesn't look like a hung one."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette

from localllmax.slot import SLOT_WAIT_ENDED_LOG, SLOT_WAIT_GIVEN_UP_LOG, SLOT_WAIT_STARTED_LOG, GenerationSlot
from tests.conftest import BASE_CONFIG, MANAGED_CONFIG, client_for, make_app, make_proxy
from tests.fakes import HELD_COMPLETION_ID, HeldEngine
from tests.harness import LeavingHarness

# A second passthrough profile, so the log lines can tell the waiting request from the holder.
TWO_PROFILES_CONFIG = BASE_CONFIG + """
[profiles."qwen3.8-other"]
kind = "passthrough"
upstream = "main"
upstream_model = "qwen3.8-27b"
"""


def chat(model: str, *, stream: bool = False) -> dict[str, object]:
    return {"model": model, "messages": [{"role": "user", "content": "Say hello."}], "stream": stream}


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
        [waiting] = slot_lines(caplog, SLOT_WAIT_STARTED_LOG)
        assert (
            f"profile=qwen3.8-other holder_profile=qwen3.8-passthrough holder_completion={HELD_COMPLETION_ID}"
            in waiting
        )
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

    [waiting] = slot_lines(caplog, SLOT_WAIT_STARTED_LOG)
    assert "holder_profile=qwen3.8-passthrough holder_completion=none" in waiting


async def test_every_request_queued_behind_a_generation_logs_its_wait(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_proxy(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as proxy:
        first = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True)))
        await engine.holding.wait()
        queued = [
            asyncio.create_task(proxy.post("/v1/chat/completions", json=chat(model)))
            for model in ("qwen3.8-other", "qwen3.8-passthrough")
        ]
        await asyncio.sleep(0.05)
        engine.release.set()
        await asyncio.gather(first, *queued)

    assert len(slot_lines(caplog, SLOT_WAIT_STARTED_LOG)) == 2
    assert len(slot_lines(caplog, SLOT_WAIT_ENDED_LOG)) == 2


@dataclass
class Busy:
    """A started proxy whose generation slot is held by a streamed reply still generating
    (`first`), until `engine.release` is set."""

    app: Starlette
    proxy: httpx.AsyncClient
    engine: HeldEngine
    first: asyncio.Task[httpx.Response]

    async def waiting_request(self, model: str) -> tuple[LeavingHarness, asyncio.Task[None]]:
        """A request from a harness that can leave, sent and now waiting for the slot."""
        harness = LeavingHarness(self.app, "/v1/chat/completions", chat(model))
        request = asyncio.create_task(harness.send_request())
        await asyncio.sleep(0.05)
        return harness, request

    async def finish_first(self) -> None:
        self.engine.release.set()
        assert (await asyncio.wait_for(self.first, timeout=2)).status_code == 200


@contextlib.asynccontextmanager
async def busy_proxy(tmp_path: Path, config: str = TWO_PROFILES_CONFIG) -> AsyncIterator[Busy]:
    engine = HeldEngine()
    async with make_app(tmp_path, engine.transport, config=config) as app, client_for(app) as proxy:
        first = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True)))
        await engine.holding.wait()
        yield Busy(app, proxy, engine, first)


async def test_a_waiting_request_whose_harness_leaves_gives_up_its_place_and_never_reaches_the_engine(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")

    async with busy_proxy(tmp_path) as busy:
        harness, request = await busy.waiting_request("qwen3.8-other")
        # The harness goes away as uvicorn reports it: a message, not a cancelled handler.
        harness.leave()
        await asyncio.wait_for(request, timeout=2)
        await busy.finish_first()

    assert busy.engine.generations == 1
    assert harness.status == 499
    [gave_up] = slot_lines(caplog, SLOT_WAIT_GIVEN_UP_LOG)
    assert "profile=qwen3.8-other" in gave_up
    assert slot_lines(caplog, SLOT_WAIT_ENDED_LOG) == []


async def test_a_request_waiting_behind_one_whose_harness_left_gets_the_slot_next(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")

    async with busy_proxy(tmp_path) as busy:
        harness, request = await busy.waiting_request("qwen3.8-other")
        behind = asyncio.create_task(busy.proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough")))
        await asyncio.sleep(0.05)
        harness.leave()
        await asyncio.wait_for(request, timeout=2)
        await busy.finish_first()
        assert (await asyncio.wait_for(behind, timeout=2)).status_code == 200

    # The first generation and the one waiting behind the request that left; not that request's.
    assert busy.engine.generations == 2
    [got] = slot_lines(caplog, SLOT_WAIT_ENDED_LOG)
    assert "profile=qwen3.8-passthrough" in got


async def test_a_managed_request_whose_harness_left_while_it_waited_records_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="localllmax")

    async with busy_proxy(tmp_path, MANAGED_CONFIG) as busy:
        harness, request = await busy.waiting_request("qwen3.8-managed")
        harness.leave()
        await asyncio.wait_for(request, timeout=2)
        await busy.finish_first()
        conversations = (await busy.proxy.get("/admin/conversations")).json()["conversations"]

    assert conversations == []
    assert len(slot_lines(caplog, SLOT_WAIT_GIVEN_UP_LOG)) == 1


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

    assert slot_lines(caplog, SLOT_WAIT_STARTED_LOG) == []
    assert slot_lines(caplog, SLOT_WAIT_ENDED_LOG) == []


async def test_a_request_given_up_while_waiting_leaves_the_slot_free_and_never_gets_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_proxy(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as proxy:
        first = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True)))
        await engine.holding.wait()
        # The request is cancelled while queued (the test transport runs the proxy in the
        # client's task, so cancelling the client cancels the queued request).
        gone = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-other")))
        await asyncio.sleep(0.05)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone

        engine.release.set()
        assert (await first).status_code == 200
        # The slot is free: a later request isn't stuck behind the one that gave up, and doesn't
        # count it as queued ahead of it.
        later = await asyncio.wait_for(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough")), timeout=2)

    assert later.status_code == 200
    assert engine.generations == 2
    # Only the request that gave up queued; the later one found the slot free.
    [waiting] = slot_lines(caplog, SLOT_WAIT_STARTED_LOG)
    assert "profile=qwen3.8-other" in waiting
    assert slot_lines(caplog, SLOT_WAIT_ENDED_LOG) == []


async def never_leaves() -> None:
    await asyncio.Event().wait()


# Driven on the slot itself: over HTTP a cancellation can't be timed to the event loop step.
@pytest.mark.parametrize("steps", range(12))
async def test_a_waiting_request_cancelled_as_the_slot_passes_to_it_never_leaves_the_slot_held_by_nobody(
    steps: int,
) -> None:
    slot = GenerationSlot()
    first = slot.hold("qwen3.8-passthrough")
    assert await first.acquire(never_leaves)
    waiting = slot.hold("qwen3.8-other")
    request = asyncio.create_task(waiting.acquire(never_leaves))
    for _ in range(3):
        await asyncio.sleep(0)

    first.release()
    # The cancellation lands this many event loop steps after the slot passes to the request.
    for _ in range(steps):
        await asyncio.sleep(0)
    request.cancel()
    try:
        got = await request
    except asyncio.CancelledError:
        got = False
    if got:
        waiting.release()

    # Either way, the slot is free for the next request.
    later = slot.hold("qwen3.8-passthrough")
    assert await asyncio.wait_for(later.acquire(never_leaves), timeout=1)
