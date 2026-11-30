"""The generation slot: the main server runs one generation at a time, shared by every harness,
so requests queue for it. A request that has to queue says so in the log, and says how long it
waited once it gets the slot, so a queued request doesn't look like a hung one."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

log = logging.getLogger("localllmax.slot")

SLOT_WAIT_STARTED_LOG = "waiting for the generation slot"
SLOT_WAIT_ENDED_LOG = "got the generation slot after waiting"
SLOT_WAIT_GIVEN_UP_LOG = "gave up waiting for the generation slot: the client left"


class GenerationSlot:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        # Requests holding the slot or queued for it. Counted here rather than read off the lock:
        # in the moment the slot passes to the next request, the lock reads as free while
        # that request still has it.
        self._claims = 0
        self._holder: SlotHold | None = None

    def hold(self, profile_name: str) -> SlotHold:
        """One request's place at the slot, not yet acquired."""
        return SlotHold(self, profile_name)

    async def take(self, hold: SlotHold, *, unless: Callable[[], Awaitable[None]] | None = None) -> bool:
        """Wait for the slot; False if `unless` finished first (the client left while queued)."""
        queued_at = time.monotonic() if self._claims else None
        if queued_at is not None:
            self._log_wait_started(hold, queued_at)
        self._claims += 1
        try:
            if queued_at is None or unless is None:
                await self._lock.acquire()
            elif not await self._acquire_unless(unless):
                self._claims -= 1
                log.info(
                    "%s profile=%s waited_seconds=%.1f",
                    SLOT_WAIT_GIVEN_UP_LOG,
                    hold.profile_name,
                    time.monotonic() - queued_at,
                )
                return False
        except BaseException:
            # Cancelled while queued: the place is freed, nothing more logged.
            self._claims -= 1
            raise
        self._holder = hold
        hold.held_since = time.monotonic()
        if queued_at is not None:
            log.info(
                "%s profile=%s waited_seconds=%.1f",
                SLOT_WAIT_ENDED_LOG,
                hold.profile_name,
                hold.held_since - queued_at,
            )
        return True

    async def _acquire_unless(self, unless: Callable[[], Awaitable[None]]) -> bool:
        """Acquire the lock, or give up if `unless` finishes first. Never returns or raises
        holding a lock it didn't report."""
        acquiring = asyncio.ensure_future(self._lock.acquire())
        leaving = asyncio.ensure_future(unless())
        try:
            await asyncio.wait({acquiring, leaving}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            await self._stop(acquiring, leaving, keep=False)
            raise
        # If the slot came free in the same moment the client left, it passes on rather than
        # going to a request that is going away.
        return await self._stop(acquiring, leaving, keep=not leaving.done())

    async def _stop(self, acquiring: asyncio.Future[Any], leaving: asyncio.Future[Any], *, keep: bool) -> bool:
        """Settle both waits; True if the lock is held, which only `keep` allows."""
        leaving.cancel()
        acquiring.cancel()
        await asyncio.gather(acquiring, leaving, return_exceptions=True)
        acquired = not acquiring.cancelled() and acquiring.exception() is None
        if acquired and not keep:
            self._lock.release()
            return False
        return acquired

    def give_back(self, hold: SlotHold) -> None:
        if self._holder is hold:
            self._holder = None
        self._claims -= 1
        self._lock.release()

    def _log_wait_started(self, hold: SlotHold, queued_at: float) -> None:
        # No holder only while the slot is passing to the next queued request.
        holder = self._holder
        log.info(
            "%s profile=%s holder_profile=%s holder_completion=%s held_seconds=%.1f",
            SLOT_WAIT_STARTED_LOG,
            hold.profile_name,
            holder.profile_name if holder else "none",
            (holder.completion_id if holder else None) or "none",
            queued_at - holder.held_since if holder else 0.0,
        )


class SlotHold:
    """One acquisition of the generation slot, released exactly once however the request ends."""

    def __init__(self, slot: GenerationSlot, profile_name: str) -> None:
        self._slot = slot
        self._held = False
        self.profile_name = profile_name
        self.held_since = 0.0
        # The reply's completion id, once the engine names it, for requests queued behind it.
        self.completion_id: str | None = None

    async def acquire(self, *, unless: Callable[[], Awaitable[None]] | None = None) -> bool:
        """Wait for the slot; False if `unless` finished first while queued."""
        self._held = await self._slot.take(self, unless=unless)
        return self._held

    def release(self) -> None:
        if self._held:
            self._held = False
            self._slot.give_back(self)
