"""The thinking governor: which thinking level a request runs at, how the engine is told,
and when to end thinking early because the reasoning is looping."""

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

# How each intervention is logged; the runtime eval finds them by these words and the completion id.
LOOP_ENDED_LOG = "thinking loop detected; ending thinking"
BUDGET_REACHED_LOG = "thinking budget reached"

# The values a harness may send in OpenAI's `reasoning_effort` field, mapped to thinking levels.
REASONING_EFFORT_TO_LEVEL: dict[str, str] = {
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
    def thinking_on(self) -> bool:
        return self.budget_tokens > 0


def resolve_level(profile: Profile, body: dict[str, Any]) -> str:
    reasoning_effort = body.get("reasoning_effort")
    if reasoning_effort is None:
        return profile.default_thinking_level
    if reasoning_effort not in REASONING_EFFORT_TO_LEVEL:
        raise InvalidRequest(
            "reasoning_effort",
            f"Unknown reasoning_effort {reasoning_effort!r}. Valid values: {', '.join(REASONING_EFFORT_TO_LEVEL)}.",
        )
    return REASONING_EFFORT_TO_LEVEL[reasoning_effort]


def prepare_request(profile: Profile, thinking: ThinkingSettings, body: dict[str, Any]) -> PreparedRequest:
    """The harness's request as the engine should see it.

    Sampler defaults for the thinking level fill gaps (a harness value of null counts as
    unset, so it can't erase a default such as `min_p: 0`). The thinking level travels as a
    reasoning budget, or as `enable_thinking: false` when off. `reasoning_effort` is consumed
    here, not forwarded: the Qwen3.8 template rejects most values and writes the rest into
    the system message, which would force a full reprocess whenever it changed (ADR 0002).
    The model name maps to the engine's. Nothing else changes.
    """
    level = resolve_level(profile, body)
    budget = thinking.levels[level]
    sampling = {**(QWEN_THINKING_SAMPLING if budget else QWEN_NON_THINKING_SAMPLING), **profile.sampling_overrides}
    harness = {
        k: v
        for k, v in body.items()
        if k != "reasoning_effort" and not (k in sampling and v is None)
    }

    thinking_fields: dict[str, Any]
    if budget:
        thinking_fields = {"reasoning_budget_tokens": budget, "reasoning_budget_message": thinking.budget_message}
        if body.get("stream"):
            # The loop detector ends thinking through the engine's control endpoint, which
            # only works while the proxy is reading a stream.
            thinking_fields["reasoning_control"] = True
    else:
        thinking_fields = {
            "chat_template_kwargs": {**(body.get("chat_template_kwargs") or {}), "enable_thinking": False}
        }
        harness.pop("chat_template_kwargs", None)

    return PreparedRequest(
        body={**sampling, **harness, **thinking_fields, "model": profile.upstream_model},
        level=level,
        budget_tokens=budget,
    )


class ThinkingWatcher:
    """Watches one reply's reasoning: reports a loop (at most once, streams only) and logs
    when the reasoning budget ran out."""

    def __init__(self, settings: ThinkingSettings, profile_name: str, prepared: PreparedRequest) -> None:
        self._settings = settings
        self._profile_name = profile_name
        self._prepared = prepared
        self._window = ""
        self._reasoning_chars = 0
        self._loop_ended = False
        self._budget_reported = False
        self.completion_id: str | None = None

    def observe(self, event: dict[str, Any]) -> bool:
        """Take one streamed event; True the first time the reasoning is seen looping."""
        self._note_id(event)
        delta = _first_choice(event).get("delta")
        reasoning = delta.get("reasoning_content") if isinstance(delta, dict) else None
        if not isinstance(reasoning, str) or not reasoning:
            return False
        self._add_reasoning(reasoning)
        if self._loop_ended or not self._looping():
            return False
        self._loop_ended = True
        self._log_intervention(LOOP_ENDED_LOG)
        return True

    def observe_completion(self, payload: dict[str, Any]) -> None:
        """Take a whole non-streamed reply. Only the budget can be noticed: it's too late to end a loop."""
        self._note_id(payload)
        message = _first_choice(payload).get("message")
        if isinstance(message, dict) and isinstance(message.get("reasoning_content"), str):
            self._add_reasoning(message["reasoning_content"])

    def _note_id(self, payload: dict[str, Any]) -> None:
        if self.completion_id is None and isinstance(payload.get("id"), str):
            self.completion_id = payload["id"]

    def _add_reasoning(self, text: str) -> None:
        self._reasoning_chars += len(text)
        self._window = (self._window + text)[-self._settings.loop_detector.window_chars :]
        # The engine forces the budget message into the reasoning when the budget runs out.
        # After the governor has ended a loop, the same message is the governor's doing.
        marker = self._settings.budget_message.strip()
        if not (self._budget_reported or self._loop_ended) and marker and marker in self._window:
            self._budget_reported = True
            self._log_intervention(BUDGET_REACHED_LOG)

    def _looping(self) -> bool:
        detector = self._settings.loop_detector
        if len(self._window) < detector.run_chars * detector.repeats:
            return False
        return self._window.count(self._window[-detector.run_chars :]) >= detector.repeats

    def _log_intervention(self, what: str) -> None:
        # Token counts arrive at the end of the reply; the usage log line for the same
        # completion id carries them.
        log.info(
            "%s profile=%s completion=%s level=%s budget_tokens=%d reasoning_chars=%d",
            what,
            self._profile_name,
            self.completion_id,
            self._prepared.level,
            self._prepared.budget_tokens,
            self._reasoning_chars,
        )


def _first_choice(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}
