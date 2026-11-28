"""Reading the engine's token counts out of replies, so cache reuse can be watched."""

from __future__ import annotations

import json
import logging
from typing import Any

log = logging.getLogger("localllmax.usage")


class UsageWatcher:
    """Collects token counts from a JSON reply or from SSE bytes as they stream past."""

    def __init__(self, profile: str) -> None:
        self._profile = profile
        self._buffer = b""
        self._usage: dict[str, Any] = {}
        self._timings: dict[str, Any] = {}

    def observe_json(self, payload: dict[str, Any]) -> None:
        if isinstance(payload.get("usage"), dict):
            self._usage = payload["usage"]
        if isinstance(payload.get("timings"), dict):
            self._timings = payload["timings"]

    def observe_sse(self, raw: bytes) -> None:
        self._buffer += raw
        *events, self._buffer = self._buffer.split(b"\n\n")
        for event in events:
            for line in event.splitlines():
                if not line.startswith(b"data:"):
                    continue
                data = line[len(b"data:"):].strip()
                if data == b"[DONE]":
                    continue
                try:
                    payload = json.loads(data)
                except ValueError:
                    continue
                if isinstance(payload, dict):
                    self.observe_json(payload)

    def log(self) -> None:
        if not self._usage and not self._timings:
            log.info("profile=%s no token counts reported", self._profile)
            return
        details = self._usage.get("prompt_tokens_details") or {}
        cached = self._timings.get("cache_n", details.get("cached_tokens"))
        processed = self._timings.get("prompt_n")
        log.info(
            "profile=%s prompt_tokens=%s cached_tokens=%s processed_tokens=%s",
            self._profile,
            self._usage.get("prompt_tokens"),
            cached,
            processed,
        )
