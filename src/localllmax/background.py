"""Work that runs after a reply has gone back to the harness, so the harness never waits on it."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable

log = logging.getLogger("localllmax.background")


class BackgroundJobs:
    """At most one job per key runs at a time. Scheduling a key that is already running makes
    it run once more afterwards, so a request that arrives mid-job is never lost."""

    def __init__(self) -> None:
        self._running: dict[str, asyncio.Task[None]] = {}
        self._again: dict[str, Callable[[], Awaitable[None]]] = {}

    def schedule(self, key: str, job: Callable[[], Awaitable[None]]) -> None:
        if key in self._running:
            self._again[key] = job
            return
        self._running[key] = asyncio.create_task(self._run(key, job))

    async def _run(self, key: str, job: Callable[[], Awaitable[None]]) -> None:
        while True:
            try:
                await job()
            except Exception:
                log.exception("background job %s failed", key)
            if key not in self._again:
                break
            job = self._again.pop(key)
        del self._running[key]

    async def wait(self) -> None:
        """Until no job is running, including ones scheduled meanwhile."""
        while self._running:
            await asyncio.gather(*self._running.values())

    async def close(self, timeout: float) -> None:
        """Give running jobs `timeout` seconds to finish, then cancel the rest."""
        try:
            await asyncio.wait_for(self.wait(), timeout)
        except TimeoutError:
            log.warning("cancelling %d background jobs at shutdown", len(self._running))
            for task in self._running.values():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*self._running.values(), return_exceptions=True)
