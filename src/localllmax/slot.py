"""The generation slot: the main server runs one generation at a time, shared by every harness,
so requests wait their turn for it. A request that has to wait says so in the log, and says how
long it waited once it gets the slot, so a waiting request doesn't look like a hung one. If its
harness leaves while it waits, it gives up its place and says that instead."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

log = logging.getLogger("localllmax.slot")

SLOT_WAIT_STARTED_LOG = "waiting for the generation slot"
SLOT_WAIT_ENDED_LOG = "got the generation slot after waiting"
SLOT_WAIT_GIVEN_UP_LOG = "gave up waiting for the generation slot: the harness left"

# Returns once the request's harness has left (disconnected or cancelled the request).
HarnessLeft = Callable[[], Awaitable[None]]


class GenerationSlot:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        # Requests holding the slot or waiting for it. Counted here rather than read off the
        # lock: in the moment the slot passes to the next request, the lock reads as free while
        # that request still has it.
        self._claims = 0
        self._holder: SlotHold | None = None

    def hold(self, profile_name: str) -> SlotHold:
        """One request's place at the slot, not yet acquired."""
        return SlotHold(self, profile_name)

    async def take(self, hold: SlotHold, harness_left: HarnessLeft) -> bool:
        """Wait for the slot; False if the harness left first, while the request waited."""
        waiting_since = time.monotonic() if self._claims else None
        if waiting_since is not None:
            self._log_wait_started(hold, waiting_since)
        self._claims += 1
        acquired = False
        try:
            if waiting_since is None:
                await self._lock.acquire()
                acquired = True
            else:
                acquired = await self._acquire_unless_left(harness_left)
                self._log_waited(SLOT_WAIT_ENDED_LOG if acquired else SLOT_WAIT_GIVEN_UP_LOG, hold, waiting_since)
        finally:
            # Gave up, or was cancelled while waiting: the place is freed.
            if not acquired:
                self._claims -= 1
        if acquired:
            self._holder = hold
            hold.held_since = time.monotonic()
        return acquired

    async def _acquire_unless_left(self, harness_left: HarnessLeft) -> bool:
        """Acquire the lock, or give up if the harness leaves first. Once the lock may be
        granted there is no await, so a cancellation can't land between granting it and
        deciding who has it: a grant the request doesn't keep is handed straight back."""
        acquiring = asyncio.ensure_future(self._lock.acquire())
        leaving = asyncio.ensure_future(harness_left())
        leaving.add_done_callback(_settled)
        try:
            await asyncio.wait({acquiring, leaving}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            self._abandon(acquiring)
            leaving.cancel()
            raise
        leaving.cancel()
        # If the slot came free in the same moment the harness left, it passes on rather than
        # going to a request that is going away.
        if acquiring.done() and not (leaving.done() and not leaving.cancelled()):
            return True
        self._abandon(acquiring)
        return False

    def _abandon(self, acquiring: asyncio.Future[Any]) -> None:
        """Stop waiting for the lock without awaiting: if it is granted anyway, give it back."""
        acquiring.cancel()
        acquiring.add_done_callback(self._release_if_granted)

    def _release_if_granted(self, acquiring: asyncio.Future[Any]) -> None:
        if not acquiring.cancelled() and acquiring.exception() is None:
            self._lock.release()

    def give_back(self, hold: SlotHold) -> None:
        if self._holder is hold:
            self._holder = None
        self._claims -= 1
        self._lock.release()

    def _log_wait_started(self, hold: SlotHold, waiting_since: float) -> None:
        # No holder only while the slot is passing to the next waiting request.
        holder = self._holder
        log.info(
            "%s profile=%s holder_profile=%s holder_completion=%s held_seconds=%.1f",
            SLOT_WAIT_STARTED_LOG,
            hold.profile_name,
            holder.profile_name if holder else "none",
            (holder.completion_id if holder else None) or "none",
            waiting_since - holder.held_since if holder else 0.0,
        )

    def _log_waited(self, what: str, hold: SlotHold, waiting_since: float) -> None:
        log.info("%s profile=%s waited_seconds=%.1f", what, hold.profile_name, time.monotonic() - waiting_since)


def _settled(task: asyncio.Future[Any]) -> None:
    """Mark a watcher's outcome as seen, so asyncio doesn't report an error nobody awaited."""
    if not task.cancelled():
        task.exception()


class SlotHold:
    """One acquisition of the generation slot, released exactly once however the request ends."""

    def __init__(self, slot: GenerationSlot, profile_name: str) -> None:
        self._slot = slot
        self._held = False
        self.profile_name = profile_name
        self.held_since = 0.0
        # The reply's completion id, once the engine names it, for requests waiting behind it.
        self.completion_id: str | None = None

    async def acquire(self, harness_left: HarnessLeft) -> bool:
        """Wait for the slot; False if the harness left first, while the request waited."""
        self._held = await self._slot.take(self, harness_left)
        return self._held

    def release(self) -> None:
        if self._held:
            self._held = False
            self._slot.give_back(self)
