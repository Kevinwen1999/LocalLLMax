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
from localllmax.replies import completion_id, streamed_reasoning, whole_reasoning

log = logging.getLogger("localllmax.governor")

# How each intervention is logged; the runtime eval finds them by these words and the completion id.
LOOP_ENDED_LOG = "thinking loop detected; ending thinking"
BUDGET_REACHED_LOG = "thinking budget reached"
BUDGET_SHRUNK_LOG = "reasoning budget shrunk to leave room for the answer within the output cap"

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
    # The most tokens the harness lets the reply have, thinking included, or None for no cap.
    output_cap: int | None

    @property
    def thinking_on(self) -> bool:
        return self.budget_tokens > 0


# The values a harness may send in Anthropic's `output_config.effort`, mapped to thinking levels.
ANTHROPIC_EFFORT_TO_LEVEL: dict[str, str] = {"low": "low", "medium": "medium", "high": "high", "max": "high"}

# llama-server's Messages endpoint copies only these fields from the top level of a request;
# any other engine field must travel under `extra_params`, or it is silently dropped.
MESSAGES_TOP_LEVEL_FIELDS = frozenset({"temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "id_slot"})


# Where each API puts the harness's output cap: Chat Completions takes either field (the engine
# stops at the smaller), Anthropic Messages only `max_tokens`.
CHAT_COMPLETIONS_CAP_FIELDS = ("max_tokens", "max_completion_tokens")
MESSAGES_CAP_FIELDS = ("max_tokens",)


def _output_cap(body: dict[str, Any], fields: tuple[str, ...]) -> int | None:
    caps = [v for f in fields if isinstance(v := body.get(f), int) and not isinstance(v, bool)]
    return min(caps) if caps else None


def _reasoning_effort_level(body: dict[str, Any]) -> str | None:
    """The thinking level the harness asks for in `reasoning_effort`, or None if it doesn't."""
    effort = body.get("reasoning_effort")
    return None if effort is None else _level_from(effort, "reasoning_effort", REASONING_EFFORT_TO_LEVEL)


def _level_from(value: Any, param: str, levels: dict[str, str]) -> str:
    if value not in levels:
        raise InvalidRequest(param, f"Unknown {param} {value!r}. Valid values: {', '.join(levels)}.")
    return levels[value]


@dataclass(frozen=True)
class _EngineFields:
    """What the governor adds to a request, whichever API it arrives in."""

    budget_tokens: int
    # Sampler defaults for the thinking level: they fill gaps, and the harness's values win.
    defaults: dict[str, Any]
    # How the thinking level is told to the engine: these win over the harness's values.
    thinking_fields: dict[str, Any]

    def split(self, top_level: frozenset[str]) -> tuple[_EngineFields, _EngineFields]:
        """These fields as (the ones named in `top_level`, the rest)."""

        def part(fields: dict[str, Any], keep: bool) -> dict[str, Any]:
            return {k: v for k, v in fields.items() if (k in top_level) == keep}

        return (
            _EngineFields(self.budget_tokens, part(self.defaults, True), part(self.thinking_fields, True)),
            _EngineFields(self.budget_tokens, part(self.defaults, False), part(self.thinking_fields, False)),
        )

    def apply(self, fields: dict[str, Any]) -> dict[str, Any]:
        # A harness value of null counts as unset, so it can't erase a default such as `min_p: 0`.
        kept = {k: v for k, v in fields.items() if not (k in self.defaults and v is None)}
        return {**self.defaults, **kept, **self.thinking_fields}


def _engine_fields(
    profile: Profile, thinking: ThinkingSettings, level: str, body: dict[str, Any], cap: int | None
) -> _EngineFields:
    budget = thinking.levels[level]
    if budget and cap is not None:
        # Thinking stays on however little room there is: turning it off would change the
        # rendered prompt and cost a full reprocess (ADR 0002). The budget doesn't.
        level_budget, budget = budget, thinking.answer_room.budget_within(budget, cap)
        if budget < level_budget:
            log.info(
                "%s profile=%s level=%s level_budget_tokens=%d max_tokens=%d budget_tokens=%d",
                BUDGET_SHRUNK_LOG,
                profile.name,
                level,
                level_budget,
                cap,
                budget,
            )
    sampling = {**(QWEN_THINKING_SAMPLING if budget else QWEN_NON_THINKING_SAMPLING), **profile.sampling_overrides}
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
    return _EngineFields(budget, sampling, thinking_fields)


def prepare_request(profile: Profile, thinking: ThinkingSettings, body: dict[str, Any]) -> PreparedRequest:
    """A Chat Completions request as the engine should see it.

    Sampler defaults for the thinking level fill gaps. The thinking level travels as a
    reasoning budget, or as `enable_thinking: false` when off. With an output cap, the budget
    shrinks to leave the answer room within it; the cap itself is sent as is. `reasoning_effort` is consumed
    here, not forwarded: the Qwen3.8 template rejects most values and writes the rest into
    the system message, which would force a full reprocess whenever it changed (ADR 0002).
    The model name maps to the engine's. Nothing else changes.
    """
    level = _reasoning_effort_level(body) or profile.default_thinking_level
    cap = _output_cap(body, CHAT_COMPLETIONS_CAP_FIELDS)
    fields = _engine_fields(profile, thinking, level, body, cap)
    harness = {k: v for k, v in body.items() if k != "reasoning_effort"}
    return PreparedRequest(
        body={**fields.apply(harness), "model": profile.upstream_model},
        level=level,
        budget_tokens=fields.budget_tokens,
        output_cap=cap,
    )


def prepare_messages_request(profile: Profile, thinking: ThinkingSettings, body: dict[str, Any]) -> PreparedRequest:
    """An Anthropic Messages request as llama-server's Messages endpoint should see it.

    The same governor fields as Chat Completions, placed where that endpoint reads them:
    at the top level if it copies them from there, otherwise under `extra_params`. The
    harness picks a thinking level with `reasoning_effort`, then `thinking` (disabled is off;
    an enabled budget picks the smallest level that covers it), then `output_config.effort`.
    All three are consumed: the engine would turn them into its own budget or
    `reasoning_effort`, bypassing the governor. As on Chat Completions, the level's budget
    shrinks to leave the answer room within `max_tokens`.
    """
    level = _messages_level(profile, thinking, body)
    cap = _output_cap(body, MESSAGES_CAP_FIELDS)
    top_level, extra = _engine_fields(profile, thinking, level, body, cap).split(MESSAGES_TOP_LEVEL_FIELDS)
    harness = {k: v for k, v in body.items() if k not in ("reasoning_effort", "thinking")}
    output_config = harness.pop("output_config", None)
    if isinstance(output_config, dict) and (rest := {k: v for k, v in output_config.items() if k != "effort"}):
        harness["output_config"] = rest
    harness_extra = harness.get("extra_params")
    return PreparedRequest(
        body={
            **top_level.apply(harness),
            "extra_params": extra.apply(harness_extra if isinstance(harness_extra, dict) else {}),
            "model": profile.upstream_model,
        },
        level=level,
        budget_tokens=top_level.budget_tokens,
        output_cap=cap,
    )


def _messages_level(profile: Profile, thinking: ThinkingSettings, body: dict[str, Any]) -> str:
    if level := _reasoning_effort_level(body):
        return level
    thinking_param = body.get("thinking")
    if isinstance(thinking_param, dict):
        if thinking_param.get("type") == "disabled":
            return "off"
        if (budget := thinking_param.get("budget_tokens")) is not None:
            return _level_for_budget(thinking, budget)
    output_config = body.get("output_config")
    if isinstance(output_config, dict) and (effort := output_config.get("effort")) is not None:
        return _level_from(effort, "output_config.effort", ANTHROPIC_EFFORT_TO_LEVEL)
    return profile.default_thinking_level


def _level_for_budget(thinking: ThinkingSettings, budget: Any) -> str:
    """The smallest thinking level whose budget covers the harness's, or the largest level.
    The governor keeps its own budgets, so a harness can't ask for unbounded thinking."""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise InvalidRequest("thinking.budget_tokens", f"thinking.budget_tokens must be a positive integer, not {budget!r}.")
    thinking_levels = sorted(((tokens, name) for name, tokens in thinking.levels.items() if tokens > 0))
    for tokens, name in thinking_levels:
        if tokens >= budget:
            return name
    return thinking_levels[-1][1]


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
        reasoning = streamed_reasoning(event)
        if not reasoning:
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
        if reasoning := whole_reasoning(payload):
            self._add_reasoning(reasoning)

    def _note_id(self, payload: dict[str, Any]) -> None:
        if self.completion_id is None:
            self.completion_id = completion_id(payload)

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

