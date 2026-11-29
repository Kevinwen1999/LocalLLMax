"""Reading the engine's token counts out of replies, so cache reuse can be watched."""

from __future__ import annotations

import logging
from typing import Any

from localllmax.replies import completion_id

log = logging.getLogger("localllmax.usage")


class UsageWatcher:
    """Collects token counts from a JSON reply or from each streamed event, in either API's shape.

    Chat Completions: llama-server reports `timings` (cache_n = prompt tokens served from
    cache, prompt_n = prompt tokens processed) on its final chunk even when the harness didn't
    ask for `usage`, so the prompt size can be recovered from timings alone.

    Anthropic Messages: `usage` has `cache_read_input_tokens` and `input_tokens`, which
    excludes cache reads. A stream sends them in `message_start` and the output count later
    in `message_delta`, so the counts are merged as they arrive.
    """

    def __init__(self, profile_name: str) -> None:
        self._profile_name = profile_name
        self._usage: dict[str, Any] = {}
        self._timings: dict[str, Any] = {}
        self._completion_id: str | None = None

    def observe(self, payload: dict[str, Any]) -> None:
        if self._completion_id is None:
            self._completion_id = completion_id(payload)
        message = payload.get("message") if payload.get("type") == "message_start" else None
        for usage in (payload.get("usage"), message.get("usage") if isinstance(message, dict) else None):
            if isinstance(usage, dict):
                self._usage.update(usage)
        if isinstance(payload.get("timings"), dict):
            self._timings = payload["timings"]

    def log(self) -> None:
        if not self._usage and not self._timings:
            log.info("profile=%s no token counts reported", self._profile_name)
            return
        usage, timings = self._usage, self._timings
        details = usage.get("prompt_tokens_details") or {}
        cached = timings.get("cache_n", details.get("cached_tokens", usage.get("cache_read_input_tokens")))
        processed = timings.get("prompt_n", usage.get("input_tokens"))
        prompt = usage.get("prompt_tokens")
        if prompt is None and cached is not None and processed is not None:
            prompt = cached + processed
        completion = usage.get("completion_tokens", usage.get("output_tokens", timings.get("predicted_n")))
        log.info(
            "profile=%s completion=%s prompt_tokens=%s cached_tokens=%s processed_tokens=%s completion_tokens=%s",
            self._profile_name,
            self._completion_id,
            prompt,
            cached,
            processed,
            completion,
        )
