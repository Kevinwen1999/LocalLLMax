"""The thinking governor: which thinking level a request runs at, and how the engine is told."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from localllmax.config import (
    QWEN_NON_THINKING_SAMPLING,
    QWEN_THINKING_SAMPLING,
    Profile,
    ThinkingSettings,
)

log = logging.getLogger("localllmax.governor")

# OpenAI-style `reasoning_effort` values a harness may send, mapped to thinking levels.
EFFORT_TO_LEVEL: dict[str, str] = {
    "none": "off",
    "minimal": "off",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
}


class InvalidRequest(ValueError):
    def __init__(self, param: str, message: str) -> None:
        super().__init__(message)
        self.param = param


@dataclass(frozen=True)
class PreparedRequest:
    """A harness request rewritten for the engine, plus the thinking level it runs at."""

    body: dict[str, Any]
    level: str
    budget_tokens: int

    @property
    def thinking(self) -> bool:
        return self.budget_tokens > 0


class ThinkingWatcher:
    """Watches a streamed reply's reasoning and says when it has fallen into a loop.

    A loop is the latest run of reasoning text (`loop_run_chars` long) appearing
    `loop_repeats` times within the recent window. Text is compared as characters, since the
    stream carries text deltas, not tokens. It reports a loop at most once per reply.
    """

    def __init__(self, settings: ThinkingSettings, profile_name: str, prepared: PreparedRequest) -> None:
        self._settings = settings
        self._profile_name = profile_name
        self._prepared = prepared
        self._window = ""
        self._reasoning_chars = 0
        self._loop_reported = False
        self._budget_reported = False
        self.completion_id: str | None = None

    def observe(self, event: dict[str, Any]) -> bool:
        """Take one streamed event; True the first time the reasoning is seen looping."""
        self._note_id(event)
        reasoning = _reasoning_delta(event)
        if not reasoning:
            return False
        self._add_reasoning(reasoning)
        if self._loop_reported or not self._looping():
            return False
        self._loop_reported = True
        self._log_intervention("thinking loop detected; ending thinking")
        return True

    def observe_completion(self, payload: dict[str, Any]) -> None:
        """Take a whole non-streamed reply. Only the budget can be noticed: it's too late to end a loop."""
        self._note_id(payload)
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("reasoning_content"), str):
                self._add_reasoning(message["reasoning_content"])

    def _note_id(self, payload: dict[str, Any]) -> None:
        if self.completion_id is None and isinstance(payload.get("id"), str):
            self.completion_id = payload["id"]

    def _add_reasoning(self, text: str) -> None:
        self._reasoning_chars += len(text)
        self._window = (self._window + text)[-self._settings.loop_window_chars :]
        # The engine forces the budget message into the reasoning when the budget runs out.
        marker = self._settings.budget_message.strip()
        if not self._budget_reported and marker and marker in self._window:
            self._budget_reported = True
            self._log_intervention("thinking budget reached")

    def _log_intervention(self, what: str) -> None:
        log.info(
            "%s profile=%s completion=%s level=%s budget_tokens=%d reasoning_chars=%d",
            what,
            self._profile_name,
            self.completion_id,
            self._prepared.level,
            self._prepared.budget_tokens,
            self._reasoning_chars,
        )

    def _looping(self) -> bool:
        run = self._settings.loop_run_chars
        if len(self._window) < run * self._settings.loop_repeats:
            return False
        return self._window.count(self._window[-run:]) >= self._settings.loop_repeats


def _reasoning_delta(event: dict[str, Any]) -> str:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return ""
    reasoning = delta.get("reasoning_content")
    return reasoning if isinstance(reasoning, str) else ""


def resolve_level(profile: Profile, body: dict[str, Any]) -> str:
    effort = body.get("reasoning_effort")
    if effort is None:
        return profile.thinking
    if effort not in EFFORT_TO_LEVEL:
        raise InvalidRequest(
            "reasoning_effort",
            f"Unknown reasoning_effort {effort!r}. Valid values: {', '.join(EFFORT_TO_LEVEL)}.",
        )
    return EFFORT_TO_LEVEL[effort]


def prepare_request(profile: Profile, thinking: ThinkingSettings, body: dict[str, Any]) -> PreparedRequest:
    """The harness's request as the engine should see it.

    Sampler defaults for the thinking level fill gaps (a harness value of null counts as
    unset, so it can't erase a default such as `min_p: 0`). The thinking level travels as a
    reasoning budget, or as `enable_thinking: false` when off. `reasoning_effort` is consumed
    here, not forwarded: the Qwen3.8 template rejects most values and writes the rest into
    the system message, which would force a full reprocess whenever it changed. The model
    name maps to the engine's. Nothing else changes.
    """
    level = resolve_level(profile, body)
    budget = thinking.levels[level]
    sampling = {**(QWEN_THINKING_SAMPLING if budget else QWEN_NON_THINKING_SAMPLING), **profile.sampling_overrides}
    harness = {
        k: v
        for k, v in body.items()
        if k != "reasoning_effort" and not (k in sampling and v is None)
    }

    governor: dict[str, Any]
    if budget:
        governor = {"reasoning_budget_tokens": budget, "reasoning_budget_message": thinking.budget_message}
        if body.get("stream"):
            # Lets the loop detector end thinking early through the engine's control endpoint.
            governor["reasoning_control"] = True
    else:
        governor = {"chat_template_kwargs": {**(body.get("chat_template_kwargs") or {}), "enable_thinking": False}}
        harness.pop("chat_template_kwargs", None)

    return PreparedRequest(
        body={**sampling, **harness, **governor, "model": profile.upstream_model},
        level=level,
        budget_tokens=budget,
    )
