"""The lookup tool (GLOSSARY.md, ADR 0007): from a managed conversation's first compaction on,
the proxy offers the model a tool to search the part of the conversation that is out of view,
and answers its calls itself, within the reply. When the model's message calls it, the proxy
runs the search, puts the call and its result in the model's view, and generates again. Any
harness tool calls in that message are dropped: a tool result has to follow the message that
called the tool, so the model makes them again once it has the result. The harness sees one
reply, with usage summed over every round, and never the tool, its calls or results.

The lookup rounds are stored beside the reply they led to (an addition, ADR 0006), and put back
before it on every later request, byte for byte.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx

from localllmax.managed import OutOfView, StreamedMessage
from localllmax.replies import first_choice
from localllmax.retrieval import Retriever
from localllmax.sse import SseDecoder
from localllmax.store import Addition, Lookup
from localllmax.text import estimated_tokens

log = logging.getLogger("localllmax.lookup")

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
# A call whose arguments aren't a JSON object with a string `query`.
NO_QUERY = "The lookup needs a `query` string."


def with_lookup_tool(body: dict[str, Any]) -> dict[str, Any]:
    """The request with the lookup tool after the harness's own tools, if it has any."""
    return {**body, "tools": [*(body.get("tools") or []), LOOKUP_TOOL]}


def lookup_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """The message's calls of the lookup tool."""
    return [call for call in message.get("tool_calls") or [] if _name(call) == LOOKUP_TOOL_NAME]


class RoundFailed(Exception):
    """The engine refused a later round of the reply; `response` is its answer, for the harness."""

    def __init__(self, response: httpx.Response) -> None:
        super().__init__(f"HTTP {response.status_code}")
        self.response = response


class Lookups:
    """The lookups of one reply: each round's hidden messages, what each call found, and the
    usage of every round so far. `shown` are the out-of-view messages already in this turn's
    view as snippets (retrieval's, on its user message); no lookup brings them back again."""

    def __init__(
        self,
        retriever: Retriever,
        out_of_view: OutOfView,
        *,
        limit: int,
        conversation_id: str,
        shown: tuple[int, ...] = (),
    ) -> None:
        self._retriever = retriever
        self._out_of_view = out_of_view
        self._limit = limit
        self._conversation_id = conversation_id
        self._shown = shown
        self._rounds: list[dict[str, Any]] = []
        self._lookups: list[Lookup] = []
        self._sources: list[int] = []
        self._usage: dict[str, Any] = {}
        self._calls = 0

    async def run(
        self,
        payload: dict[str, Any],
        messages: list[dict[str, Any]],
        generate: Callable[[list[dict[str, Any]]], Awaitable[httpx.Response]],
    ) -> dict[str, Any]:
        """The reply the harness gets, from the engine's first round (`payload`, for the model's
        view `messages`): while the model's message calls lookup, answer it and generate the next
        round, each seeing the lookup rounds before it. The last round's reply, with usage
        summed over every round. Raises RoundFailed if the engine refuses a later round."""
        self.count_usage(payload)
        while lookup_calls(message := first_choice(payload).get("message") or {}):
            if self.past_the_limit:
                # The model was told the limit is reached, and still calls: end the reply here.
                payload = without_lookup_calls(payload)
                break
            messages = [*messages, *await self.answer(message)]
            response = await generate(messages)
            if response.status_code != 200:
                raise RoundFailed(response)
            payload = response.json()
            self.count_usage(payload)
        return {**payload, "usage": self.usage} if self.usage else payload

    @property
    def past_the_limit(self) -> bool:
        """The model has been told the limit is reached: a reply still calling lookup ends."""
        return self._calls > self._limit

    @property
    def usage(self) -> dict[str, Any]:
        """The token counts of every round so far, summed."""
        return dict(self._usage)

    def count_usage(self, payload: dict[str, Any]) -> None:
        """Add one round's token counts (from a reply, or a streamed event carrying them) to the
        reply's; other usage fields are the last round's."""
        for key, value in (payload.get("usage") or {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                self._usage[key] = (self._usage.get(key) or 0) + value
            else:
                self._usage[key] = value

    async def answer(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """The hidden messages for one round: the model's message with only its lookup calls
        (its harness calls are dropped), then a result for each call."""
        started = time.perf_counter()
        calls = lookup_calls(message)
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
    """A streamed reply that may look things up, relayed to the harness event by event as one
    stream (ADR 0007). Thinking and text go out as they arrive; tool calls, the finish and the
    usage are held until the model's message ends. If it called lookup, the lookup is answered
    and the next round streamed on; otherwise the harness's calls go out whole, then one finish,
    with usage summed over every round. Every event carries the first round's completion id.

    `open_round` streams one more round for the model's view so far; `observe_round` gives, for
    each round, what sees its events from the engine (the slot and the thinking governor)."""

    def __init__(
        self,
        lookups: Lookups,
        first: httpx.Response,
        messages: list[dict[str, Any]],
        open_round: Callable[[list[dict[str, Any]]], Awaitable[httpx.Response]],
        observe_round: Callable[[], Callable[[dict[str, Any]], Awaitable[None]]],
    ) -> None:
        self._lookups = lookups
        self._response = first
        self._messages = messages
        self._open_round = open_round
        self._observe_round = observe_round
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
        A stream that breaks off ends without it, as the engine's would; a later round the engine
        refuses or can't be reached for ends with an error event."""
        while True:
            observe = self._observe_round()
            streamed = StreamedMessage()
            held: list[dict[str, Any]] = []
            decoder = SseDecoder()
            try:
                async for data in self._response.aiter_bytes():
                    for event in decoder.feed(data):
                        await observe(event)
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
            if not lookup_calls(message) or self._lookups.past_the_limit:
                async for last in self._ending(message, held):
                    yield last
                return
            self._messages = [*self._messages, *await self._lookups.answer(message)]
            self._new_round = {
                field for field, heard in (("content", self._heard_content), ("reasoning_content", self._heard_thinking))
                if "".join(heard)
            }
            try:
                self._response = await self._open_round(self._messages)
            except httpx.TransportError as exc:
                yield _unavailable(exc)
                return
            if self._response.status_code != 200:
                yield _engine_error(self._response.status_code, await self._response.aread())
                return

    async def aclose(self) -> None:
        await self._response.aclose()

    def _relayed_part(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """The part of an engine event the harness gets as it arrives: its thinking and text (a
        later round's set apart from the last round's by a blank line), and the reply's opening
        role; not its tool calls, finish or usage. None if there is none."""
        choice = first_choice(event)
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return None
        kept = {key: value for key, value in delta.items() if key not in ("tool_calls", "role") and value not in (None, "")}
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

    async def _ending(self, message: dict[str, Any], held: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any] | str]:
        """The end of the reply: the harness's tool calls whole, then the held finish and usage."""
        last_round, dropped = _without_lookup_calls_in(message)
        calls = last_round.get("tool_calls") or []
        # The transcript holds the reply as the harness heard it, every round's thinking and
        # text; the model's view, after lookup rounds, holds the last round's own (`seen`).
        self.message = {"role": "assistant", "content": "".join(self._heard_content)}
        if thinking := "".join(self._heard_thinking):
            self.message["reasoning_content"] = thinking
        if calls:
            self.message["tool_calls"] = calls
        self.seen = last_round if self._lookups.looked_up else None
        if calls:
            delta = {"tool_calls": [{"index": i, **call} for i, call in enumerate(calls)]}
            yield self._as_first_round({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        for event in held:
            choice = first_choice(event)
            ending: dict[str, Any] = {**event}
            if event.get("choices"):
                finish = _finish(choice.get("finish_reason"), last_round, dropped)
                ending["choices"] = [{**choice, "delta": {}, "finish_reason": finish}]
            if "usage" in event:
                ending["usage"] = self._lookups.usage
            yield self._as_first_round(ending)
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


def without_lookup_calls(payload: dict[str, Any]) -> dict[str, Any]:
    """The reply with the lookup calls taken out of its message: for a model that still calls
    after the limit, so the harness never sees them."""
    choice = first_choice(payload)
    message, dropped = _without_lookup_calls_in(choice.get("message") or {})
    finish = _finish(choice.get("finish_reason"), message, dropped)
    return {**payload, "choices": [{**choice, "message": message, "finish_reason": finish}]}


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
