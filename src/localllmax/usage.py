"""Reading the engine's token counts out of replies, so cache reuse can be watched, and
noticing a reply that ran into the harness's output cap."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from localllmax.governor import PreparedRequest
from localllmax.replies import completion_id, finish_reason, reported_usage, streamed_reasoning, whole_reasoning

log = logging.getLogger("localllmax.usage")

# The finish reasons that mean the reply stopped at the output cap: Chat Completions, then Messages.
ENDED_ON_CAP = frozenset({"length", "max_tokens"})

CAP_REACHED_LOG = "reply ended on the output cap"

# Counts a text's tokens with the engine's tokenizer, or gives None if it can't.
TokenCounter = Callable[[str], Awaitable[int | None]]


class UsageWatcher:
    """Collects token counts from a JSON reply or from each streamed event, in either API's shape.

    Chat Completions: llama-server reports `timings` (cache_n = prompt tokens served from
    cache, prompt_n = prompt tokens processed) on its final chunk even when the harness didn't
    ask for `usage`, so the prompt size can be recovered from timings alone.

    Anthropic Messages: `usage` has `cache_read_input_tokens` and `input_tokens`, which
    excludes cache reads. A stream sends them in `message_start` and the output count later
    in `message_delta`, so the counts are merged as they arrive.

    The harness's output cap counts thinking too, so a reply that ends on it is logged as a
    warning with how much of it was thinking. The engine doesn't report that count, so the
    reasoning is kept and tokenized only when it's needed.
    """

    def __init__(self, profile_name: str, prepared: PreparedRequest) -> None:
        self._profile_name = profile_name
        self._prepared = prepared
        self._usage: dict[str, Any] = {}
        self._timings: dict[str, Any] = {}
        self._completion_id: str | None = None
        self._finish_reason: str | None = None
        self._reasoning: list[str] = []

    @property
    def completion_id(self) -> str | None:
        """The reply's completion id, once a payload has named it."""
        return self._completion_id

    def observe(self, event: dict[str, Any]) -> None:
        """Take one streamed event."""
        self._observe(event, streamed_reasoning(event))

    def observe_completion(self, payload: dict[str, Any]) -> None:
        """Take a whole non-streamed reply."""
        self._observe(payload, whole_reasoning(payload))

    def observe_reasoning(self, reasoning: str) -> None:
        """Take thinking the reply's output cap counted but its payload doesn't carry: a whole
        reply's earlier lookup rounds', kept apart from the thinking that follows."""
        if reasoning and self._prepared.thinking_on:
            self._reasoning.append(f"{reasoning}\n\n")

    def _observe(self, payload: dict[str, Any], reasoning: str) -> None:
        if self._completion_id is None:
            self._completion_id = completion_id(payload)
        self._finish_reason = finish_reason(payload) or self._finish_reason
        self._usage.update(reported_usage(payload))
        if isinstance(payload.get("timings"), dict):
            self._timings = payload["timings"]
        if reasoning and self._prepared.thinking_on:
            self._reasoning.append(reasoning)

    async def log(self, count_tokens: TokenCounter) -> None:
        """Log the reply's token counts, and warn if it ended on the output cap. `count_tokens`
        sizes the thinking for that warning."""
        self._log_counts()
        if self._finish_reason in ENDED_ON_CAP:
            await self._warn_cap_reached(count_tokens)

    def _log_counts(self) -> None:
        if not self._usage and not self._timings:
            log.info(
                "profile=%s completion=%s no token counts reported max_tokens=%s finish_reason=%s",
                self._profile_name,
                self._completion_id,
                _shown(self._prepared.output_cap),
                _shown(self._finish_reason),
            )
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
            "profile=%s completion=%s prompt_tokens=%s cached_tokens=%s processed_tokens=%s completion_tokens=%s"
            " max_tokens=%s finish_reason=%s",
            self._profile_name,
            self._completion_id,
            prompt,
            cached,
            processed,
            completion,
            _shown(self._prepared.output_cap),
            _shown(self._finish_reason),
        )

    async def _warn_cap_reached(self, count_tokens: TokenCounter) -> None:
        thinking = ""
        if self._prepared.thinking_on:
            counted = await count_tokens("".join(self._reasoning)) if self._reasoning else 0
            thinking = f" thinking_tokens={_shown(counted, missing='unknown')}"
        log.warning(
            "%s profile=%s completion=%s max_tokens=%s%s; raise the harness's output limit, which counts"
            " thinking as well as the answer",
            CAP_REACHED_LOG,
            self._profile_name,
            self._completion_id,
            _shown(self._prepared.output_cap),
            thinking,
        )


def _shown(value: int | str | None, *, missing: str = "none") -> int | str:
    """A log field's value, with a word in place of a missing one."""
    return missing if value is None else value
