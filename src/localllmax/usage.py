"""Reading the engine's token counts out of replies, so cache reuse can be watched."""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("localllmax.usage")


class UsageWatcher:
    """Collects token counts from a JSON reply or from each streamed event.

    llama-server reports `timings` (cache_n = prompt tokens served from cache, prompt_n =
    prompt tokens processed) on its final chunk even when the harness didn't ask for
    `usage`, so the prompt size can be recovered from timings alone.
    """

    def __init__(self, profile_name: str) -> None:
        self._profile_name = profile_name
        self._usage: dict[str, Any] = {}
        self._timings: dict[str, Any] = {}
        self._completion_id: str | None = None

    def observe(self, payload: dict[str, Any]) -> None:
        if self._completion_id is None and isinstance(payload.get("id"), str):
            self._completion_id = payload["id"]
        if isinstance(payload.get("usage"), dict):
            self._usage = payload["usage"]
        if isinstance(payload.get("timings"), dict):
            self._timings = payload["timings"]

    def log(self) -> None:
        if not self._usage and not self._timings:
            log.info("profile=%s no token counts reported", self._profile_name)
            return
        details = self._usage.get("prompt_tokens_details") or {}
        cached = self._timings.get("cache_n", details.get("cached_tokens"))
        processed = self._timings.get("prompt_n")
        prompt = self._usage.get("prompt_tokens")
        if prompt is None and cached is not None and processed is not None:
            prompt = cached + processed
        completion = self._usage.get("completion_tokens", self._timings.get("predicted_n"))
        log.info(
            "profile=%s completion=%s prompt_tokens=%s cached_tokens=%s processed_tokens=%s completion_tokens=%s",
            self._profile_name,
            self._completion_id,
            prompt,
            cached,
            processed,
            completion,
        )
