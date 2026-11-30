"""The generation slot: the main server runs one generation at a time, shared by every harness,
so requests queue for it. A request that has to queue says so in the log, and says how long it
waited once it gets the slot, so a queued request doesn't look like a hung one."""

from __future__ import annotations

import asyncio
import logging
import time

log = logging.getLogger("localllmax.slot")

SLOT_TAKEN_LOG = "waiting for the generation slot"
SLOT_WAIT_ENDED_LOG = "got the generation slot after waiting"


class GenerationSlot:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._holder: SlotHold | None = None

    def hold(self, profile_name: str) -> SlotHold:
        """One request's place at the slot, not yet acquired."""
        return SlotHold(self, profile_name)


class SlotHold:
    """One acquisition of the generation slot, released exactly once however the request ends."""

    def __init__(self, slot: GenerationSlot, profile_name: str) -> None:
        self._slot = slot
        self._profile_name = profile_name
        self._held = False
        self._held_since = 0.0
        # Set by the request once the engine's reply names its completion.
        self.completion_id: str | None = None

    async def acquire(self) -> None:
        holder = self._slot._holder
        queued_at = time.monotonic() if self._slot._lock.locked() else None
        if queued_at is not None and holder is not None:
            log.info(
                "%s profile=%s holder_profile=%s holder_completion=%s held_seconds=%.1f",
                SLOT_TAKEN_LOG,
                self._profile_name,
                holder._profile_name,
                holder.completion_id or "none",
                queued_at - holder._held_since,
            )
        await self._slot._lock.acquire()
        self._held = True
        self._held_since = time.monotonic()
        self._slot._holder = self
        if queued_at is not None:
            log.info(
                "%s profile=%s waited_seconds=%.1f",
                SLOT_WAIT_ENDED_LOG,
                self._profile_name,
                self._held_since - queued_at,
            )

    def release(self) -> None:
        if self._held:
            self._held = False
            self._slot._holder = None
            self._slot._lock.release()
