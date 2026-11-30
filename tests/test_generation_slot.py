"""Requests queued behind the one generation the main server runs at a time are logged, so a
queued request doesn't look like a hung one."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import httpx
import pytest

from localllmax.slot import SLOT_WAIT_ENDED_LOG, SLOT_WAIT_GIVEN_UP_LOG, SLOT_WAIT_STARTED_LOG
from tests.conftest import BASE_CONFIG, MANAGED_CONFIG, make_app, make_proxy
from tests.fakes import HELD_COMPLETION_ID, HeldEngine
from tests.harness import DisconnectingClient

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


async def test_a_queued_request_whose_client_leaves_gives_up_its_place_and_never_reaches_the_engine(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_app(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as app:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as proxy:
            first = asyncio.create_task(
                proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True))
            )
            await engine.holding.wait()
            leaving = DisconnectingClient(app, "/v1/chat/completions", chat("qwen3.8-other"))
            queued = asyncio.create_task(leaving.send_request())
            await asyncio.sleep(0.05)

            # The client goes away as uvicorn reports it: a message, not a cancelled handler.
            leaving.leave()
            await asyncio.wait_for(queued, timeout=2)

            engine.release.set()
            assert (await first).status_code == 200

    assert engine.generations == 1
    [gave_up] = slot_lines(caplog, SLOT_WAIT_GIVEN_UP_LOG)
    assert "profile=qwen3.8-other" in gave_up
    assert slot_lines(caplog, SLOT_WAIT_ENDED_LOG) == []


async def test_a_request_queued_behind_one_whose_client_left_gets_the_slot_next(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_app(tmp_path, engine.transport, config=TWO_PROFILES_CONFIG) as app:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as proxy:
            first = asyncio.create_task(
                proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True))
            )
            await engine.holding.wait()
            leaving = DisconnectingClient(app, "/v1/chat/completions", chat("qwen3.8-other"))
            queued = asyncio.create_task(leaving.send_request())
            await asyncio.sleep(0.05)
            behind = asyncio.create_task(proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough")))
            await asyncio.sleep(0.05)
            leaving.leave()
            await queued

            engine.release.set()
            responses = await asyncio.wait_for(asyncio.gather(first, behind), timeout=2)

    assert [r.status_code for r in responses] == [200, 200]
    # The first generation and the one queued behind the request that left; not that request's.
    assert engine.generations == 2
    [got] = slot_lines(caplog, SLOT_WAIT_ENDED_LOG)
    assert "profile=qwen3.8-passthrough" in got


async def test_a_managed_request_whose_client_left_while_queued_records_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    engine = HeldEngine()
    caplog.set_level(logging.INFO, logger="localllmax")

    async with make_app(tmp_path, engine.transport, config=MANAGED_CONFIG) as app:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as proxy:
            first = asyncio.create_task(
                proxy.post("/v1/chat/completions", json=chat("qwen3.8-passthrough", stream=True))
            )
            await engine.holding.wait()
            leaving = DisconnectingClient(app, "/v1/chat/completions", chat("qwen3.8-managed"))
            queued = asyncio.create_task(leaving.send_request())
            await asyncio.sleep(0.05)
            leaving.leave()
            await queued
            engine.release.set()
            await first

            conversations = (await proxy.get("/admin/conversations")).json()["conversations"]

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
