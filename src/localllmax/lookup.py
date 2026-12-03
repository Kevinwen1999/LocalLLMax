"""The rounds of a managed reply: its lookups and its answer retry.

The lookup tool (GLOSSARY.md, ADR 0007): from a managed conversation's first compaction on,
the proxy offers the model a tool to search the part of the conversation that is out of view,
and answers its calls itself, within the reply. When the model's message calls it, the proxy
runs the search, puts the call and its result in the model's view, and generates again. Any
harness tool calls in that message are dropped: a tool result has to follow the message that
called the tool, so the model makes them again once it has the result. The harness sees one
reply, with usage summed over every round, and never the tool, its calls or results.

The lookup rounds are stored beside the reply they led to (an addition, ADR 0006), and put back
before it on every later request, byte for byte.

Every managed reply runs through here, with the tool offered or not, for its answer retry
(ADR 0008): a message that thought, then ended with no text and no tool calls (an empty answer)
is sent back once as the start of the model's next round, its thinking closed and nothing after
it, and the model writes its answer there. The thinking and that answer make one message, which
renders as the model generated it, so the retry adds nothing to store.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, NamedTuple

import httpx

from localllmax.governor import RoundLimits
from localllmax.managed import OutOfView, StreamedMessage
from localllmax.replies import first_choice
from localllmax.retrieval import Retriever
from localllmax.sse import SseDecoder
from localllmax.store import Addition, Lookup
from localllmax.text import estimated_tokens, message_text

log = logging.getLogger("localllmax.lookup")
# Logged with the reply's completion id right after it, for every answer retry; the recall
# eval finds the retried replies by it.
ANSWER_RETRY_LOG = "answer retry of empty answer in reply"

LOOKUP_TOOL_NAME = "lookup_earlier_conversation"
LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": LOOKUP_TOOL_NAME,
        "description": (
            "Search the earlier part of this conversation, which is no longer in view (only its summary "
            "is), and get back the passages that match. Use it when you need a detail from earlier that "
            "the summary doesn't give."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in words likely to appear there."}
            },
            "required": ["query"],
        },
    },
}
LIMIT_REACHED = "lookup limit reached; answer from what you have"
# The finish of a reply whose rounds used up the harness's output cap (Chat Completions').
CAP_REACHED = "length"
# A call whose arguments aren't a JSON object with a string `query`.
NO_QUERY = "The lookup needs a `query` string."


def with_lookup_tool(body: dict[str, Any]) -> dict[str, Any]:
    """The request with the lookup tool after the harness's own tools, if it has any."""
    return {**body, "tools": [*(body.get("tools") or []), LOOKUP_TOOL]}


def lookup_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """The message's calls of the lookup tool."""
    return [call for call in message.get("tool_calls") or [] if _name(call) == LOOKUP_TOOL_NAME]


def says_nothing(message: dict[str, Any]) -> bool:
    """The message has no text and no tool calls."""
    return not message_text(message.get("content")).strip() and not message.get("tool_calls")


def is_empty_answer(message: dict[str, Any], finish: str | None) -> bool:
    """The model's message thought, then ended of its own accord without saying anything."""
    return finish == "stop" and bool(message.get("reasoning_content")) and says_nothing(message)


def prefill(empty: dict[str, Any]) -> dict[str, Any]:
    """An empty answer as the start of the model's message for the engine to continue: its
    thinking, closed, and nothing after it."""
    return {"role": "assistant", "content": "", "reasoning_content": empty["reasoning_content"]}


# What an answer retry's request adds to the round request: llama-server continues the trailing
# assistant message after its thinking ("content"). Its own guess for a message with thinking
# and no text would resume the thinking, and it refuses a continuation with a generation prompt.
CONTINUE_AFTER_THINKING = {"add_generation_prompt": False, "continue_final_message": "content"}


def continued(empty: dict[str, Any], continuation: dict[str, Any]) -> dict[str, Any]:
    """The model's message as one: an empty answer's thinking, exactly as the retry sent it,
    then what the retry wrote after it. The thinking was closed, so the retry adds none; a whole
    reply from llama-server repeats the prefilled thinking, which is not taken twice."""
    return {**continuation, "role": "assistant", "reasoning_content": empty["reasoning_content"]}


class RoundFailed(Exception):
    """The engine refused a later lookup round of the reply; `response` is its answer, for the
    harness. (A refused answer retry leaves the reply empty instead.)"""

    def __init__(self, response: httpx.Response) -> None:
        super().__init__(f"HTTP {response.status_code}")
        self.response = response


class Ending(NamedTuple):
    """How a reply ends early, with a round that called lookup: on the output cap (`finish`
    "length"), or, past the lookup limit, as the harness's calls left in its message end it
    (`finish` None)."""

    finish: str | None


class Lookups:
    """The rounds of one managed reply: each lookup round's hidden messages, what each call
    found, whether the reply has had its answer retry, and the usage of every round so far.
    `out_of_view` is what lookups search, None if the reply isn't offered the tool. `shown` are
    the out-of-view messages already in this turn's view as snippets (retrieval's, on its user
    message); no lookup brings them back again. `limits` keeps what the reply's output cap and
    reasoning budget have left for its rounds."""

    def __init__(
        self,
        retriever: Retriever,
        out_of_view: OutOfView | None,
        limits: RoundLimits,
        *,
        limit: int,
        conversation_id: str,
        shown: tuple[int, ...] = (),
    ) -> None:
        self._limits = limits
        self._retriever = retriever
        self._out_of_view = out_of_view
        self._limit = limit
        self._conversation_id = conversation_id
        self._shown = shown
        self._rounds: list[dict[str, Any]] = []
        self._lookups: list[Lookup] = []
        self._sources: list[int] = []
        self._counts: dict[str, dict[str, Any]] = {"usage": {}, "timings": {}}
        self._first_id: str | None = None
        self._calls = 0
        self._retried = False
        # The thinking of the empty answer the retry continues, counted against the reasoning
        # budget already, until the round after the retry is counted.
        self._counted_thinking: str | None = None

    @property
    def offers_tool(self) -> bool:
        """The reply is offered the lookup tool."""
        return self._out_of_view is not None

    def lookup_calls(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """The message's calls of the lookup tool, if the reply is offered it."""
        return lookup_calls(message) if self.offers_tool else []

    async def run(
        self,
        payload: dict[str, Any],
        body: dict[str, Any],
        send: Callable[[dict[str, Any]], Awaitable[httpx.Response]],
        observe: Callable[[dict[str, Any]], None] = lambda payload: None,
    ) -> dict[str, Any]:
        """The reply the harness gets, from the engine's first round (`payload`, for the request
        `body`): while the model's message calls lookup, answer it and `send` the next round's
        request, which sees the lookup rounds before it and asks for what the reply's output cap
        and reasoning budget have left. An empty answer is continued once, the same way, and
        stays empty if the engine can't continue it. The last round's reply, as one reply: the
        first round's completion id, and token counts summed over every round. A round that ends
        the reply (it used up the cap, or calls past the limit) ends it without its lookup calls.
        `observe` sees every round's reply. Raises RoundFailed if the engine refuses a later
        lookup round."""
        self.count_usage(payload)
        observe(payload)
        messages = body["messages"]
        while True:
            choice = first_choice(payload)
            message = choice.get("message") or {}
            retrying = None
            if self.lookup_calls(message):
                if (ending := await self.end_of_round(message, generated_tokens(payload))) is not None:
                    payload = without_lookup_calls(payload, finish=ending.finish)
                    break
                messages = [*messages, *await self.answer(message)]
                response = await send(self.round_request(body, messages))
                if response.status_code != 200:
                    raise RoundFailed(response)
            elif await self.retries(message, choice.get("finish_reason"), generated_tokens(payload)):
                retrying = message
                try:
                    response = await send(self.retry_request(body, messages, message))
                except httpx.TransportError as exc:
                    self.retry_failed(exc)
                    break
                if response.status_code != 200:
                    self.retry_failed(response)
                    break
            else:
                break
            payload = response.json()
            self.count_usage(payload)
            observe(payload)
            if retrying is not None:
                choice = first_choice(payload)
                whole = self.after_retry(retrying, choice.get("message") or {})
                payload = {**payload, "choices": [{**choice, "message": whole}]}
        return self.as_one_reply(payload)

    async def retries(self, message: dict[str, Any], finish: str | None, generated: int | None) -> bool:
        """Whether to continue the model's message after its thinking: it is an empty answer,
        the reply hasn't retried yet, and its output cap has room left. Counts the message
        against the cap if so."""
        if self._retried or not is_empty_answer(message, finish):
            return False
        await self._limits.spend(generated, message)
        if self._limits.used_up:
            return False
        self._retried = True
        self._counted_thinking = message["reasoning_content"]
        log.info(
            "%s %s of conversation %s: continuing it after its thinking",
            ANSWER_RETRY_LOG,
            self._first_id,
            self._conversation_id,
        )
        return True

    def retry_request(
        self, body: dict[str, Any], messages: list[dict[str, Any]], empty: dict[str, Any]
    ) -> dict[str, Any]:
        """The answer retry's request: the round request for the model's view `messages`, with
        the empty answer after them for the engine to continue after its thinking."""
        return {**self.round_request(body, [*messages, prefill(empty)]), **CONTINUE_AFTER_THINKING}

    def after_retry(self, empty: dict[str, Any], continuation: dict[str, Any]) -> dict[str, Any]:
        """The model's message after its answer retry, as one; logs a retry that is empty too."""
        whole = continued(empty, continuation)
        if says_nothing(whole):
            log.warning(
                "answer retry of reply %s in conversation %s is an empty answer too; the reply reaches the harness empty",
                self._first_id,
                self._conversation_id,
            )
        return whole

    def retry_failed(self, cause: httpx.TransportError | httpx.Response) -> None:
        """Log an answer retry the engine couldn't be reached for, or refused (`cause` is then
        its answer, read)."""
        reason = repr(cause) if isinstance(cause, httpx.TransportError) else (
            f"HTTP {cause.status_code} {cause.content[:200].decode(errors='replace')}"
        )
        log.warning(
            "answer retry of reply %s in conversation %s failed (%s); the reply reaches the harness empty",
            self._first_id,
            self._conversation_id,
            reason,
        )

    async def end_of_round(self, message: dict[str, Any], generated: int | None) -> Ending | None:
        """Count a round whose message called lookup against the reply's output cap and
        reasoning budget; how the reply ends with it, or None if the next round goes ahead."""
        # The round after an answer retry is the retry's message, whose thinking is the empty
        # answer's, already counted.
        if self._counted_thinking is not None:
            message, self._counted_thinking = {**message, "reasoning_content": ""}, None
        await self._limits.spend(generated, message)
        if self._limits.used_up:
            return Ending(CAP_REACHED)
        if self._calls > self._limit:
            # The model was told the limit is reached, and still calls.
            return Ending(None)
        return None

    def round_request(self, body: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, Any]:
        """The next round's request: `body` for the model's view `messages`, asking only for what
        the reply's output cap and reasoning budget have left."""
        return {**body, **self._limits.next_round(body), "messages": messages}

    @property
    def earlier_thinking(self) -> str:
        """The thinking of the rounds before the reply's last, which the harness of a whole
        reply never sees but the reply's output cap counted; each round's apart from the last."""
        thoughts = (message.get("reasoning_content") or "" for message in self._rounds if message["role"] == "assistant")
        return "\n\n".join(thought for thought in thoughts if thought)

    def as_one_reply(self, payload: dict[str, Any]) -> dict[str, Any]:
        """A round's reply or event as part of the whole reply: the first round's completion id,
        and the token counts it carries summed over every round."""
        whole = {**payload, "id": self._first_id} if self._first_id and "id" in payload else dict(payload)
        for field, summed in self._counts.items():
            if field in payload and summed:
                whole[field] = dict(summed)
        return whole

    def count_usage(self, payload: dict[str, Any]) -> None:
        """Add one round's token counts (from a reply, or a streamed event carrying them) to the
        reply's: `usage`, and the engine's `timings` (counts and times; its rates are the last
        round's, as are any other fields)."""
        self._first_id = self._first_id or payload.get("id")
        for field, summed in self._counts.items():
            for key, value in (payload.get(field) or {}).items():
                adds_up = isinstance(value, (int, float)) and not isinstance(value, bool)
                if adds_up and (field == "usage" or key.endswith("_n") or key.endswith("_ms")) and "per" not in key:
                    summed[key] = (summed.get(key) or 0) + value
                else:
                    summed[key] = value

    async def answer(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """The hidden messages for one round: the model's message with only its lookup calls
        (its harness calls are dropped), then a result for each call."""
        started = time.perf_counter()
        calls = self.lookup_calls(message)
        hidden = [{**message, "tool_calls": calls}]
        logged = []
        for call in calls:
            self._calls += 1
            result, outcome = await self._result(call)
            logged.append(outcome)
            hidden.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
        self._rounds += hidden
        log.info(
            "lookup round for conversation %s: %s; about %d tokens added, %.0f ms",
            self._conversation_id,
            "; ".join(logged),
            sum(estimated_tokens(message["content"]) for message in hidden[1:]),
            (time.perf_counter() - started) * 1000,
        )
        return hidden

    async def _result(self, call: dict[str, Any]) -> tuple[str, str]:
        """The result of one call, and what it came to, for the log line."""
        if self._calls > self._limit:
            return LIMIT_REACHED, "a call past the limit"
        query = _query(call)
        if query is None:
            return NO_QUERY, "a call without a query"
        # Only calls of an offered tool are answered (lookup_calls).
        assert self._out_of_view is not None
        # Not what this turn's view already shows: retrieval's snippets and earlier lookups'.
        corpus = self._out_of_view.corpus
        unseen = corpus.excluding_also((*self._shown, *self._sources))
        retrieval = await self._retriever.look_up(self._out_of_view._replace(corpus=unseen), query)
        lookup = retrieval.lookup()
        self._lookups.append(lookup)
        self._sources += retrieval.sources
        return lookup.result, f"query {query!r}, {len(retrieval.snippets)} snippets"

    @property
    def looked_up(self) -> bool:
        """The reply has had a lookup round."""
        return bool(self._rounds)

    def addition(self, *, seen: dict[str, Any] | None = None) -> Addition | None:
        """The lookup rounds, to store beside the reply they led to, with the reply as the model
        gave it if that isn't the transcript's (`seen`); None if there were none."""
        if not self._rounds:
            return None
        return Addition(
            sources=tuple(self._sources), rounds=tuple(self._rounds), lookups=tuple(self._lookups), seen=seen
        )


class LookupStream:
    """A streamed managed reply, relayed to the harness event by event as one stream across its
    rounds (ADR 0007, 0008). Thinking and text go out as they arrive; the finish and the usage
    are held until the model's message ends, and so are tool calls if the reply is offered the
    lookup tool (they go out as they arrive if not). If the message called lookup, the lookup is
    answered and the next round streamed on; if it is an empty answer, its answer retry is
    streamed on; otherwise the harness's held calls go out whole, then one finish, with usage
    summed over every round. Every event carries the first round's completion id.

    `first` is the engine's stream for the request `body`; `open_round` streams one more
    round's request (which sees the lookup rounds so far and asks for what the reply's output
    cap and reasoning budget have left); `observe` sees every round's events from the engine
    (the slot and the thinking governor, which watches across rounds)."""

    def __init__(
        self,
        lookups: Lookups,
        first: httpx.Response,
        body: dict[str, Any],
        open_round: Callable[[dict[str, Any]], Awaitable[httpx.Response]],
        observe: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self._lookups = lookups
        self._response = first
        self._body = body
        self._messages = body["messages"]
        self._open_round = open_round
        self._observe = observe
        self._completion_id: str | None = None
        # Whether the harness has had an event yet: only the first keeps the engine's role delta.
        self._opened = False
        # The text and thinking the harness has had, every round's.
        self._heard_content: list[str] = []
        self._heard_thinking: list[str] = []
        # The delta fields whose next text opens a later round, after an earlier round's.
        self._new_round: set[str] = set()
        # Once the stream has ended whole: the reply as recorded (as the harness heard it), and,
        # after lookup rounds, the last round's message as the model gave it.
        self.message: dict[str, Any] | None = None
        self.seen: dict[str, Any] | None = None

    async def events(self) -> AsyncIterator[dict[str, Any] | str]:
        """What the harness gets: JSON events, then the literal "[DONE]" if the reply ended whole.
        A stream that breaks off ends without it, as the engine's would; a later lookup round the
        engine refuses or can't be reached for ends with an error event, and an answer retry it
        refuses or can't be reached for ends the reply empty, as it was."""
        # The empty answer the round now streaming continues, if it is an answer retry.
        retrying: dict[str, Any] | None = None
        while True:
            streamed = StreamedMessage()
            held: list[dict[str, Any]] = []
            decoder = SseDecoder()
            try:
                async for data in self._response.aiter_bytes():
                    for event in decoder.feed(data):
                        await self._observe(event)
                        self._completion_id = self._completion_id or event.get("id")
                        if "error" in event:
                            yield event
                            return
                        streamed.observe(event)
                        self._lookups.count_usage(event)
                        if (relayed := self._relayed_part(event)) is not None:
                            yield relayed
                        if first_choice(event).get("finish_reason") or "usage" in event:
                            held.append(event)
            except httpx.TransportError as exc:
                yield _unavailable(exc)
                return
            finally:
                await self._response.aclose()
            if not streamed.finished:
                return
            message = streamed.message()
            if retrying is not None:
                message, retrying = self._lookups.after_retry(retrying, message), None
            generated = next((n for event in reversed(held) if (n := generated_tokens(event)) is not None), None)
            if not self._lookups.lookup_calls(message):
                finish = next((f for event in held if (f := first_choice(event).get("finish_reason"))), None)
                if await self._lookups.retries(message, finish, generated) and await self._open_retry(message):
                    retrying = message
                    continue
                async for last in self._ending(message, held):
                    yield last
                return
            if (ending := await self._lookups.end_of_round(message, generated)) is not None:
                async for last in self._ending(message, held, finish=ending.finish):
                    yield last
                return
            self._messages = [*self._messages, *await self._lookups.answer(message)]
            self._new_round = {
                field for field, heard in (("content", self._heard_content), ("reasoning_content", self._heard_thinking))
                if "".join(heard)
            }
            try:
                self._response = await self._open_round(self._lookups.round_request(self._body, self._messages))
            except httpx.TransportError as exc:
                yield _unavailable(exc)
                return
            if self._response.status_code != 200:
                yield _engine_error(self._response.status_code, await self._response.aread())
                return

    async def aclose(self) -> None:
        await self._response.aclose()

    async def _open_retry(self, empty: dict[str, Any]) -> bool:
        """Stream the answer retry of an empty answer, continued after its thinking; False if
        the engine refuses it or can't be reached for it."""
        try:
            response = await self._open_round(self._lookups.retry_request(self._body, self._messages, empty))
        except httpx.TransportError as exc:
            self._lookups.retry_failed(exc)
            return False
        if response.status_code != 200:
            await response.aread()
            await response.aclose()
            self._lookups.retry_failed(response)
            return False
        self._response = response
        return True

    def _relayed_part(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """The part of an engine event the harness gets as it arrives: its thinking and text (a
        later round's set apart from the last round's by a blank line), and the reply's opening
        role; not its finish or usage, nor its tool calls if the reply is offered the lookup
        tool. None if there is none."""
        choice = first_choice(event)
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return None
        held = ("tool_calls", "role") if self._lookups.offers_tool else ("role",)
        kept = {key: value for key, value in delta.items() if key not in held and value not in (None, "")}
        for field in self._new_round.intersection(kept):
            kept[field] = f"\n\n{kept[field]}"
            self._new_round.discard(field)
        if not self._opened and "role" in delta:
            kept = {"role": delta["role"], **kept}
        if not kept:
            return None
        self._opened = True
        self._heard_content.append(kept.get("content") or "")
        self._heard_thinking.append(kept.get("reasoning_content") or "")
        relayed = {key: value for key, value in event.items() if key != "usage"}
        relayed["choices"] = [{**choice, "delta": kept, "finish_reason": None}]
        return self._as_first_round(relayed)

    async def _ending(
        self, message: dict[str, Any], held: list[dict[str, Any]], *, finish: str | None = None
    ) -> AsyncIterator[dict[str, Any] | str]:
        """The end of the reply: the harness's tool calls whole, unless they went out as they
        came (no lookup tool offered), then the held finish (`finish` in its place, if given)
        and usage."""
        offered = self._lookups.offers_tool
        last_round, dropped = _without_lookup_calls_in(message) if offered else (message, False)
        calls = last_round.get("tool_calls") or []
        # The transcript holds the reply as the harness heard it, every round's thinking and
        # text; the model's view, after lookup rounds, holds the last round's own (`seen`).
        self.message = {"role": "assistant", "content": "".join(self._heard_content)}
        if thinking := "".join(self._heard_thinking):
            self.message["reasoning_content"] = thinking
        if calls:
            self.message["tool_calls"] = calls
        self.seen = last_round if self._lookups.looked_up else None
        if calls and offered:
            delta = {"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]}
            yield self._as_first_round({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        for event in held:
            choice = first_choice(event)
            ending: dict[str, Any] = {**event}
            if event.get("choices"):
                ending_finish = finish or _finish(choice.get("finish_reason"), last_round, dropped)
                ending["choices"] = [{**choice, "delta": {}, "finish_reason": ending_finish}]
            yield self._as_first_round(self._lookups.as_one_reply(ending))
        yield "[DONE]"

    def _as_first_round(self, event: dict[str, Any]) -> dict[str, Any]:
        base = {"id": self._completion_id, "object": "chat.completion.chunk"}
        return {**base, **{k: v for k, v in event.items() if k not in base}}


def _engine_error(status: int, content: bytes) -> dict[str, Any]:
    """An engine's refusal of a later round, as an error event in the stream (the harness has
    the stream's 200 already)."""
    try:
        error = json.loads(content).get("error")
    except ValueError:
        error = None
    return {"error": error if isinstance(error, dict) else {"code": status, "message": content.decode(errors="replace")}}


def _unavailable(exc: httpx.TransportError) -> dict[str, Any]:
    """An engine that couldn't be reached for a round, as an error event in the stream."""
    return {"error": {"code": 503, "message": f"the engine is unavailable: {exc!r}"}}


def _without_lookup_calls_in(message: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """The message with its lookup calls taken out, and whether it had any."""
    calls = message.get("tool_calls") or []
    kept = [call for call in calls if _name(call) != LOOKUP_TOOL_NAME]
    without = {key: value for key, value in message.items() if key != "tool_calls"}
    if kept:
        without["tool_calls"] = kept
    return without, len(kept) != len(calls)


def _finish(finish: str | None, message: dict[str, Any], dropped: bool) -> str | None:
    """A reply's finish: once lookup calls past the limit were dropped from its message, as the
    harness's calls left in it end it."""
    if not dropped:
        return finish
    return "tool_calls" if message.get("tool_calls") else "stop"


def without_lookup_calls(payload: dict[str, Any], *, finish: str | None = None) -> dict[str, Any]:
    """The reply with the lookup calls taken out of its message, so the harness never sees
    them: for a model that still calls after the limit, or a round that used up the output cap
    (which ends the reply on the cap, `finish`)."""
    choice = first_choice(payload)
    message, dropped = _without_lookup_calls_in(choice.get("message") or {})
    finish = finish or _finish(choice.get("finish_reason"), message, dropped)
    return {**payload, "choices": [{**choice, "message": message, "finish_reason": finish}]}


def generated_tokens(payload: dict[str, Any]) -> int | None:
    """How many tokens a round generated, thinking included, as the engine reported them in a
    reply or in a stream's final event; None if it didn't."""
    usage = payload.get("usage") or {}
    timings = payload.get("timings") or {}
    count = usage.get("completion_tokens", timings.get("predicted_n"))
    return count if isinstance(count, int) else None


def _name(call: Any) -> str | None:
    function = call.get("function") if isinstance(call, dict) else None
    return function.get("name") if isinstance(function, dict) else None


def _query(call: dict[str, Any]) -> str | None:
    try:
        arguments = json.loads(call["function"].get("arguments") or "{}")
    except (KeyError, TypeError, ValueError):
        return None
    query = arguments.get("query") if isinstance(arguments, dict) else None
    return query if isinstance(query, str) and query.strip() else None
