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
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from localllmax.managed import OutOfView
from localllmax.replies import first_choice
from localllmax.retrieval import Retriever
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
        self._count_usage(payload)
        while lookup_calls(message := first_choice(payload).get("message") or {}):
            if self._calls > self._limit:
                # The model was told the limit is reached, and still calls: end the reply here.
                payload = without_lookup_calls(payload)
                break
            messages = [*messages, *await self._answer(message)]
            response = await generate(messages)
            if response.status_code != 200:
                raise RoundFailed(response)
            payload = response.json()
            self._count_usage(payload)
        return {**payload, "usage": self._usage} if self._usage else payload

    def _count_usage(self, payload: dict[str, Any]) -> None:
        """Add one round's token counts to the reply's (other usage fields are the last round's)."""
        for key, value in (payload.get("usage") or {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                self._usage[key] = (self._usage.get(key) or 0) + value
            else:
                self._usage[key] = value

    async def _answer(self, message: dict[str, Any]) -> list[dict[str, Any]]:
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

    def addition(self) -> Addition | None:
        """The lookup rounds, to store beside the reply they led to; None if there were none."""
        if not self._rounds:
            return None
        return Addition(sources=tuple(self._sources), rounds=tuple(self._rounds), lookups=tuple(self._lookups))


def without_lookup_calls(payload: dict[str, Any]) -> dict[str, Any]:
    """The reply with the lookup calls taken out of its message: for a model that still calls
    after the limit, so the harness never sees them."""
    choice = first_choice(payload)
    message = choice.get("message") or {}
    kept = [call for call in message.get("tool_calls") or [] if _name(call) != LOOKUP_TOOL_NAME]
    message = {key: value for key, value in message.items() if key != "tool_calls"}
    if kept:
        message["tool_calls"] = kept
    finish = choice.get("finish_reason") if kept else "stop"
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
