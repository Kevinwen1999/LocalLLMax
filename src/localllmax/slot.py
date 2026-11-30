"""The generation slot: the main server runs one generation at a time, shared by every harness,
so requests queue for it. A request that has to queue says so in the log, and says how long it
waited once it gets the slot, so a queued request doesn't look like a hung one."""

from __future__ import annotations

import asyncio
import logging
import time

log = logging.getLogger("localllmax.slot")

SLOT_WAIT_STARTED_LOG = "waiting for the generation slot"
SLOT_WAIT_ENDED_LOG = "got the generation slot after waiting"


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

    async def take(self, hold: SlotHold) -> None:
        queued_at = time.monotonic() if self._claims else None
        if queued_at is not None:
            self._log_wait_started(hold, queued_at)
        self._claims += 1
        try:
            await self._lock.acquire()
        except BaseException:
            # Given up while queued (the harness went away): the place is freed, nothing more logged.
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

    async def acquire(self) -> None:
        await self._slot.take(self)
        self._held = True

    def release(self) -> None:
        if self._held:
            self._held = False
            self._slot.give_back(self)
