"""The thinking governor: which thinking level a request runs at, how the engine is told,
and when to end thinking early because the reasoning is looping."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from localllmax.config import (
    QWEN_NON_THINKING_SAMPLING,
    QWEN_THINKING_SAMPLING,
    AnswerRoom,
    Profile,
    ThinkingSettings,
)
from localllmax.replies import completion_id, streamed_reasoning, whole_reasoning
from localllmax.text import estimated_tokens

log = logging.getLogger("localllmax.governor")

# How each intervention is logged; the runtime eval finds them by these words and the completion id.
LOOP_ENDED_LOG = "thinking loop detected; ending thinking"
BUDGET_REACHED_LOG = "thinking budget reached"
BUDGET_SHRUNK_LOG = "reasoning budget shrunk to leave room for the answer within the output cap"

# How much of the reasoning budget a stream's reasoning events must reach before its line ends
# are counted with the engine's tokenizer. Events run a little under tokens (about 4% at
# b12835), so half the budget starts counting well before the budget is near.
LINE_END_COUNTING_FROM = 0.5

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
    # How far past the budget the engine may think while the proxy waits for a line end to end
    # the thinking at: a streamed reply's `line_end_wait_tokens`, less what the answer room takes.
    line_end_wait_tokens: int = 0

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
    line_end_wait_tokens: int
    # Sampler defaults for the thinking level: they fill gaps, and the harness's values win.
    defaults: dict[str, Any]
    # How the thinking level is told to the engine: these win over the harness's values.
    thinking_fields: dict[str, Any]

    def split(self, top_level: frozenset[str]) -> tuple[_EngineFields, _EngineFields]:
        """These fields as (the ones named in `top_level`, the rest)."""

        def part(keep: bool) -> _EngineFields:
            def kept(fields: dict[str, Any]) -> dict[str, Any]:
                return {k: v for k, v in fields.items() if (k in top_level) == keep}

            return replace(self, defaults=kept(self.defaults), thinking_fields=kept(self.thinking_fields))

        return part(True), part(False)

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
    line_end_wait = 0
    if budget:
        # The proxy ends a stream's thinking at a line end past the budget (ThinkingWatcher), so
        # the engine's own cut comes later on a stream.
        limit = _engine_thinking_limit(
            budget, thinking.line_end_wait_tokens if body.get("stream") else 0, thinking.answer_room, cap
        )
        line_end_wait = max(0, limit - budget)
        thinking_fields = {
            "reasoning_budget_tokens": budget + line_end_wait,
            "reasoning_budget_message": thinking.budget_message,
        }
        # The template writes the level it is told into the system message (ADR 0009).
        effort = thinking.template_effort.get(level)
        if effort or "chat_template_kwargs" in body:
            told = {"reasoning_effort": effort} if effort else {}
            thinking_fields["chat_template_kwargs"] = _template_settings(body, told)
        if body.get("stream"):
            # The loop detector ends thinking through the engine's control endpoint, which
            # only works while the proxy is reading a stream.
            thinking_fields["reasoning_control"] = True
    else:
        thinking_fields = {"chat_template_kwargs": _template_settings(body, {"enable_thinking": False})}
    return _EngineFields(budget, line_end_wait, sampling, thinking_fields)


def _engine_thinking_limit(budget: int, line_end_wait: int, answer_room: AnswerRoom, cap: int | None) -> int:
    """How far the engine may think before cutting the thinking itself: the reasoning budget plus
    the wait for a line end, the wait never taken from the answer room within `cap`."""
    limit = budget + line_end_wait
    return limit if cap is None else max(budget, answer_room.budget_within(limit, cap))


def _template_settings(body: dict[str, Any], governor: dict[str, Any]) -> dict[str, Any]:
    """The harness's `chat_template_kwargs` with the governor's on top. A `reasoning_effort` of the
    harness's own is dropped: the governor alone tells the template the thinking level."""
    harness = body.get("chat_template_kwargs") or {}
    return {**{k: v for k, v in harness.items() if k != "reasoning_effort"}, **governor}


def prepare_request(profile: Profile, thinking: ThinkingSettings, body: dict[str, Any]) -> PreparedRequest:
    """A Chat Completions request as the engine should see it.

    Sampler defaults for the thinking level fill gaps. The thinking level travels as a
    reasoning budget, plus the level's name in the chat template (`template_effort`), or as
    `enable_thinking: false` when off. With an output cap, the budget shrinks to leave the
    answer room within it; the cap itself is sent as is. A stream's budget reaches the engine
    raised by the line end wait, since the proxy ends its thinking at a line end itself. The harness's `reasoning_effort` is
    consumed here, not forwarded: the Qwen3.8 template rejects most of its values, and the
    governor alone tells it the level. The template writes that level into the system message,
    so a change of level reprocesses the whole prompt once (ADR 0009).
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
        line_end_wait_tokens=fields.line_end_wait_tokens,
    )


def prepare_messages_request(profile: Profile, thinking: ThinkingSettings, body: dict[str, Any]) -> PreparedRequest:
    """An Anthropic Messages request as llama-server's Messages endpoint should see it.

    The same governor fields as Chat Completions, placed where that endpoint reads them:
    at the top level if it copies them from there, otherwise under `extra_params`. The
    harness picks a thinking level with `reasoning_effort`, then `thinking` (disabled is off;
    an enabled budget picks the smallest level that covers it), then `output_config.effort`.
    All three are consumed: the engine would turn them into its own budget or
    `reasoning_effort`, bypassing the governor. As on Chat Completions, the level's budget
    shrinks to leave the answer room within `max_tokens`, and the template is told the level.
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
        line_end_wait_tokens=top_level.line_end_wait_tokens,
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


class RoundLimits:
    """What one reply's output cap and reasoning budget leave for its next round (a lookup round
    or its answer retry), as its rounds spend them (ADR 0007): the harness's cap and the reasoning budget cover the whole
    reply, so each later round asks the engine only for what the earlier ones left, the budget
    shrunk again to leave the answer its room within what is left of the cap. `count_tokens`
    sizes a round's reasoning with the engine's tokenizer (None if it can't)."""

    def __init__(
        self,
        thinking: ThinkingSettings,
        prepared: PreparedRequest,
        count_tokens: Callable[[str], Awaitable[int | None]],
    ) -> None:
        self._answer_room = thinking.answer_room
        self._cap = prepared.output_cap
        self._budget = prepared.budget_tokens
        # A round that starts within the budget may think on past it while the proxy waits for a
        # line end; one that starts past it has spent the wait already, like the rest.
        self._line_end_wait = prepared.line_end_wait_tokens
        self._count_tokens = count_tokens
        self._generated = 0
        self._reasoned = 0

    async def spend(self, generated_tokens: int | None, message: dict[str, Any]) -> None:
        """Count one finished round, whose model message is `message`: the tokens it generated,
        thinking included (as the engine reported them), and its thinking."""
        reasoning = message.get("reasoning_content") or ""
        reasoned = (await self._count_tokens(reasoning) or estimated_tokens(reasoning)) if reasoning else 0
        self._reasoned += reasoned
        if generated_tokens is None:
            # The engine reported no count: the thinking, and an estimate of the rest it said.
            said = json.dumps([message.get("content") or "", message.get("tool_calls") or []], ensure_ascii=False)
            generated_tokens = reasoned + estimated_tokens(said)
        self._generated += generated_tokens

    @property
    def used_up(self) -> bool:
        """The output cap has nothing left for another round."""
        return self._cap is not None and self._generated >= self._cap

    def next_round(self, body: dict[str, Any]) -> dict[str, Any]:
        """The fields of the request that the next round asks the engine with: the request's own
        output cap fields lowered to what is left, and the reasoning budget to what is left."""
        fields: dict[str, Any] = {}
        left = None if self._cap is None else self._cap - self._generated
        if left is not None:
            fields.update({field: left for field in CHAT_COMPLETIONS_CAP_FIELDS if field in body})
        if "reasoning_budget_tokens" in body:
            budget = max(0, self._budget - self._reasoned)
            wait = self._line_end_wait if budget else 0
            # A spent budget still asks for one token: what the engine does with 0 isn't pinned down.
            fields["reasoning_budget_tokens"] = max(1, _engine_thinking_limit(budget, wait, self._answer_room, left))
        return fields


class ThinkingWatcher:
    """Watches one reply's reasoning, across its lookup rounds: reports a loop (at most once,
    streams only), reports the first line end once the reasoning budget is spent (streams only,
    once per round), and logs when the budget ran out and where the thinking was cut. A cut asked
    for at a line end lands there or a token or two past it, decoded while the request to end the
    thinking was on its way (docs/research/line-end-cut-2026-12-04.md). Its completion id is the
    round now generating, the one to end thinking in."""

    def __init__(
        self,
        settings: ThinkingSettings,
        profile_name: str,
        prepared: PreparedRequest,
        count_tokens: Callable[[str], Awaitable[int | None]],
    ) -> None:
        self._settings = settings
        self._profile_name = profile_name
        self._prepared = prepared
        self._count_tokens = count_tokens
        self._window = ""
        self._reasoning_chars = 0
        self._loop_ended = False
        self._budget_reported = False
        # The reply's reasoning, in tokens through the last line end counted, and since then
        # (its text, and its events).
        self._counted_tokens = 0
        self._uncounted = ""
        self._uncounted_events = 0
        # Reasoning events, about a token each: an estimate that runs low, so only a gate.
        self._reasoning_events = 0
        # The round now generating has been asked to end its thinking at a line end, and the
        # engine took the request.
        self._line_end_asked = False
        self._ended_at_line_end = False
        # How long the engine took to answer that request: it goes on generating meanwhile.
        self._control_ms: int | None = None
        self.completion_id: str | None = None

    async def observe(self, event: dict[str, Any]) -> bool:
        """Take one streamed event; True when the thinking should end now: the first time the
        reasoning is seen looping, or at its first line end once the reasoning budget is spent."""
        self._note_id(event)
        reasoning = streamed_reasoning(event)
        if not reasoning:
            return False
        self._add_reasoning(reasoning)
        if self._loop_ended:
            return False
        if self._looping():
            self._loop_ended = True
            self._log_intervention(LOOP_ENDED_LOG)
            return True
        return await self._line_end_past_budget(reasoning)

    async def _line_end_past_budget(self, reasoning: str) -> bool:
        self._reasoning_events += 1
        self._uncounted_events += 1
        self._uncounted += reasoning
        if self._line_end_asked or not self._prepared.line_end_wait_tokens or "\n" not in reasoning:
            return False
        if self._reasoning_events < self._prepared.budget_tokens * LINE_END_COUNTING_FROM:
            return False  # far from the budget: counted at a later line end, all at once
        # Decided without waiting on the tokenizer: the engine goes on generating meanwhile, and
        # the thinking is to end right after this line end (it lands there or a token or two
        # later, those decoded before the request reaches the engine). The reasoning is counted exactly
        # through the last line end checked, plus about a token per event since.
        if self._counted_tokens + self._uncounted_events >= self._prepared.budget_tokens:
            self._line_end_asked = self._ended_at_line_end = True
            return True
        text, self._uncounted, self._uncounted_events = self._uncounted, "", 0
        self._counted_tokens += await self._count_tokens(text) or estimated_tokens(text)
        return False

    def end_refused(self) -> None:
        """The engine refused to end the thinking it was asked to: the cut, when it comes, is the
        engine's own. Not asked again in this round."""
        self._ended_at_line_end = False

    def end_taken(self, control_ms: int) -> None:
        """The engine took the request to end the thinking, answering in `control_ms`. What it
        generated meanwhile still comes before the budget message, past the line end."""
        self._control_ms = control_ms

    def observe_completion(self, payload: dict[str, Any]) -> None:
        """Take a whole non-streamed reply. Only the budget can be noticed: it's too late to end a loop."""
        self._note_id(payload)
        if reasoning := whole_reasoning(payload):
            self._add_reasoning(reasoning)

    def _note_id(self, payload: dict[str, Any]) -> None:
        # The generation now running: across a reply's lookup rounds, the latest round's.
        now = completion_id(payload) or self.completion_id
        if now != self.completion_id:
            # A new round, watched afresh: past the budget its thinking is ended at a line end too.
            self._line_end_asked = self._ended_at_line_end = False
            self._control_ms = None
            if self._loop_ended:
                # A loop ended in an earlier round: a loop in this one is ended too, and the
                # ended one's repeats don't count against it.
                self._loop_ended = False
                self._window = ""
        self.completion_id = now

    def _add_reasoning(self, text: str) -> None:
        self._reasoning_chars += len(text)
        self._window = (self._window + text)[-self._settings.loop_detector.window_chars :]
        # The engine forces the budget message into the reasoning when the budget runs out.
        # After the governor has ended a loop, the same message is the governor's doing.
        marker = self._settings.budget_message.strip()
        if not (self._budget_reported or self._loop_ended) and marker and marker in self._window:
            self._budget_reported = True
            # Where the thinking was ended: at the line end the proxy waited for, or by the engine
            # at its own limit (the budget, plus the wait on a stream). A line-end cut lands at the
            # line end or a token or two past it, decoded before the request to end the thinking
            # reached the engine: logged with the request's time.
            if not self._ended_at_line_end:
                self._log_intervention(BUDGET_REACHED_LOG, cut="engine")
                return
            # Up to the message as written, its leading space included, where it's whole in view.
            message_at = self._window.find(self._settings.budget_message)
            before = self._window[: message_at if message_at >= 0 else self._window.index(marker)]
            past_line_end = before[before.rfind("\n") + 1 :]
            control_ms = "-" if self._control_ms is None else str(self._control_ms)
            self._log_intervention(
                BUDGET_REACHED_LOG, cut="line_end", details=f"control_ms={control_ms} past_line_end={past_line_end!r}"
            )

    def _looping(self) -> bool:
        detector = self._settings.loop_detector
        if len(self._window) < detector.run_chars * detector.repeats:
            return False
        return self._window.count(self._window[-detector.run_chars :]) >= detector.repeats

    def _log_intervention(self, what: str, cut: str | None = None, details: str = "") -> None:
        # Token counts arrive at the end of the reply; the usage log line for the same
        # completion id carries them.
        log.info(
            "%s profile=%s completion=%s level=%s budget_tokens=%d reasoning_chars=%d%s%s",
            what,
            self._profile_name,
            self.completion_id,
            self._prepared.level,
            self._prepared.budget_tokens,
            self._reasoning_chars,
            "" if cut is None else f" cut={cut}",
            f" {details}" if details else "",
        )

