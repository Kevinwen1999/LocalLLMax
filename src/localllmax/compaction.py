"""Compaction: keeping a managed conversation's prompt near its target size.

After each recorded turn, a background job counts the conversation's next prompt exactly. Past
the trigger, it removes the oldest messages from the model's view until the prompt is about the
target, has the worker model fold them (without their thinking) into the conversation's
summary and core memory, and saves a snapshot. For each durable fact in the removed messages,
the worker decides whether to add it to core memory, update the fact it changes, or delete one
it retracts. The transcript keeps every message word for word; only the point where the
model's view starts moves. The new layout takes effect from the next request, which
pays one full reprocess (ADR 0002). The harness never waits on any of this.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any, Literal, NamedTuple

import httpx

from localllmax.config import ManagedSettings
from localllmax.managed import model_view, system_prompt_length
from localllmax.store import CompactedView, Store
from localllmax.text import message_text
from localllmax.tokens import count_prompt_tokens

log = logging.getLogger("localllmax.compaction")

# One change to the core memory. Flat, with every field present, so a small model fills it in
# reliably: `id` is 0 for an add, and `fact` is empty for a delete.
CHANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["add", "update", "delete"]},
        "id": {"type": "integer"},
        "fact": {"type": "string"},
    },
    "required": ["action", "id", "fact"],
    "additionalProperties": False,
}
FOLD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"summary": {"type": "string"}, "changes": {"type": "array", "items": CHANGE_SCHEMA}},
    "required": ["summary", "changes"],
    "additionalProperties": False,
}

FOLD_INSTRUCTIONS = """You maintain the memory of a long conversation between a user and an AI assistant. The \
oldest messages are leaving the assistant's view; the summary and core memory you keep are all it \
will have of them. You are given the summary so far, the core memory so far (numbered facts), and \
the messages to fold in. Return two things.

summary: the summary so far with the messages folded in. Keep what the assistant will need later: \
the user's goals and requirements, decisions made and why, facts established, names, file paths, \
commands and code identifiers, and anything still open or promised. Where the messages change an \
earlier fact or decision, keep only the new one. Drop pleasantries and anything superseded. Write \
compact prose or bullet points, at most about 400 words.

changes: your changes to the core memory, the short list of durable facts the assistant must never \
forget: names, decisions, constraints and the user's preferences, each in one short sentence. Code \
details such as function names and signatures belong in the summary, not in core memory. For each \
such fact in the messages, decide one change:
- add: core memory doesn't have it yet. {"action": "add", "id": 0, "fact": "<the fact>"}
- update: it changes a numbered fact, because the user changed their mind or things moved on. \
{"action": "update", "id": <its number>, "fact": "<the fact as it now stands>"}. Never add a fact \
that contradicts one already in core memory: update that one instead.
- delete: the user retracted or dropped a numbered fact, or it no longer holds. \
{"action": "delete", "id": <its number>, "fact": ""}. Delete a dropped requirement or preference; \
don't update it to say it no longer applies.
Give each numbered fact at most one change: to change a fact, update it; don't delete it as well. \
Leave out facts core memory already has and passing details. Return no changes if nothing durable \
changed. Keep core memory to at most about 20 facts."""

# Tool results can be huge; the summary needs their gist, not every byte.
MAX_CHARS_PER_MESSAGE = 4000
FOLD_MAX_TOKENS = 2000
# A fold that takes longer than this has failed; the next turn tries again.
WORKER_TIMEOUT_SECONDS = 300.0


class Compactor:
    def __init__(
        self, store: Store, client: httpx.AsyncClient, settings: ManagedSettings, worker_url: str | None
    ) -> None:
        self._store = store
        self._client = client
        self._settings = settings
        self._worker_url = worker_url

    async def compact_if_needed(self, conversation_id: str, engine_url: str, rendering: dict[str, Any]) -> None:
        """Compact the conversation if its next prompt would be past the trigger. `rendering`
        holds the request fields that change how the prompt renders (its tools, for one), so
        the count is the prompt the engine will really see."""
        info = self._store.conversation(conversation_id)
        stored = self._store.transcript(conversation_id)
        if info is None or stored is None or self._worker_url is None:
            return
        global_memory = self._store.global_memory()

        async def size(through: int) -> int:
            view = model_view(stored, global_memory=global_memory, view=CompactedView(info.summary, through))
            return await count_prompt_tokens(self._client, engine_url, {**rendering, "messages": view})

        current = info.view
        before = await size(current.through)
        if before <= self._settings.compaction_trigger_tokens:
            return
        cuts = cut_points(stored, current.through)
        if len(cuts) < 2:
            log.warning("conversation %s is %d tokens in a single step; nothing to compact", conversation_id, before)
            return
        # The fewest oldest steps to remove (always keeping the latest) that bring the prompt
        # under the target; the new summary takes about the old one's room.
        low, high = 1, len(cuts) - 1
        while low < high:
            middle = (low + high) // 2
            if await size(cuts[middle]) <= self._settings.compaction_target_tokens:
                high = middle
            else:
                low = middle + 1
        through = cuts[low]
        removed = stored[cuts[0]:through]

        folded = await self._fold(current, removed)
        if folded is None:
            return
        if self._store.compact(conversation_id, replace(folded, through=through), replacing=current):
            log.info(
                "compacted conversation %s: %d messages folded into the summary and core memory; prompt was %d tokens",
                conversation_id,
                len(removed),
                before,
            )

    async def _fold(self, view: CompactedView, removed: list[dict[str, Any]]) -> CompactedView | None:
        """The summary and core memory with the removed messages folded in, in as many passes
        as the worker's context needs; None if the worker couldn't fold one of them."""
        for chunk in _chunks(_as_text(removed), self._settings.compaction_fold_chars):
            folded = await self._fold_pass(view, chunk)
            if folded is None:
                return None
            view = folded
        return view

    async def _fold_pass(self, view: CompactedView, messages_text: str) -> CompactedView | None:
        numbered = "\n".join(f"{number}. {fact}" for number, fact in enumerate(view.core_memory, start=1))
        request = {
            "messages": [
                {"role": "system", "content": FOLD_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": f"Summary so far:\n{view.summary.strip() or '(none yet)'}\n\n"
                    f"Core memory so far:\n{numbered or '(none yet)'}\n\n"
                    f"Messages to fold in:\n{messages_text}",
                },
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "fold", "schema": FOLD_SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.3,
            "max_tokens": FOLD_MAX_TOKENS,
        }
        try:
            reply = await self._client.post(
                f"{self._worker_url}/v1/chat/completions", json=request, timeout=WORKER_TIMEOUT_SECONDS
            )
            reply.raise_for_status()
            folded = json.loads(reply.json()["choices"][0]["message"]["content"])
            summary, changes = folded["summary"], folded["changes"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("the worker could not fold the messages; compaction skipped until the next turn: %r", exc)
            return None
        if not isinstance(summary, str) or not summary.strip():
            log.warning("the worker returned an empty summary; compaction skipped until the next turn")
            return None
        if not isinstance(changes, list):
            log.warning("the worker's core memory changes were not a list; compaction skipped until the next turn")
            return None
        core_memory = _apply_changes(view.core_memory, [c for c in map(_parse_change, changes) if c is not None])
        return replace(view, summary=summary.strip(), core_memory=core_memory)


class Change(NamedTuple):
    """One change the worker makes to core memory. `number` names an existing fact (counting
    from 1) for an update or delete."""

    action: Literal["add", "update", "delete"]
    number: int
    fact: str


def _parse_change(raw: Any) -> Change | None:
    fields = raw if isinstance(raw, dict) else {}
    action, number, fact = fields.get("action"), fields.get("id"), str(fields.get("fact") or "").strip()
    if action in ("add", "update") and fact or action == "delete":
        return Change(action, number if isinstance(number, int) else 0, fact)
    log.warning("ignoring a core memory change the worker got wrong: %r", raw)
    return None


def _apply_changes(core_memory: tuple[str, ...], changes: list[Change]) -> tuple[str, ...]:
    """Core memory after the worker's changes; new facts go at the end. A small worker model is
    sloppy with these, so they are read for what they mean rather than applied in order: a fact
    both deleted and updated is replaced, and an update or delete naming no fact is ignored
    (adding it instead could contradict the fact it meant; the summary still has it)."""
    numbers = range(1, len(core_memory) + 1)
    updated: dict[int, str] = {}
    deleted: set[int] = set()
    added: list[str] = []
    for change in changes:
        if change.action == "add":
            added.append(change.fact)
        elif change.number not in numbers:
            log.warning("ignoring a core memory change naming no fact: %r", change)
        elif change.action == "update":
            updated[change.number] = change.fact
        else:
            deleted.add(change.number)
    kept = [
        updated.get(number, fact)
        for number, fact in enumerate(core_memory, start=1)
        if number in updated or number not in deleted
    ]
    # A fact the core memory already has isn't added twice.
    return tuple(dict.fromkeys([*kept, *added]))


def cut_points(stored: list[dict[str, Any]], through: int) -> list[int]:
    """Where the model's view may start, from the current start on: at a user message, or at
    the step after a tool result (so a tool call is never parted from its result). Cutting
    inside an agent turn keeps that turn's user request pinned in view (see model_view)."""
    first = max(system_prompt_length(stored), through)
    cuts = [first]
    for i in range(first + 1, len(stored)):
        role, previous = stored[i].get("role"), stored[i - 1].get("role")
        if role == "user" or (role == "assistant" and previous == "tool"):
            cuts.append(i)
    return cuts


def _as_text(messages: list[dict[str, Any]]) -> list[str]:
    """The messages as lines of plain text for the summarizer, without their thinking."""
    lines = []
    for message in messages:
        role = message.get("role")
        text = message_text(message.get("content"))
        if len(text) > MAX_CHARS_PER_MESSAGE:
            text = text[:MAX_CHARS_PER_MESSAGE] + " [...]"
        if role == "tool":
            lines.append(f"Tool result: {text}")
            continue
        if text:
            lines.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            lines.append(f"Assistant called {function.get('name')}({function.get('arguments')})")
    return lines


def _chunks(lines: list[str], max_chars: int) -> list[str]:
    """The lines joined into pieces of at most about `max_chars` each (a single line may be longer)."""
    chunks: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if chunks[-1] and size + len(line) > max_chars:
            chunks.append([])
            size = 0
        chunks[-1].append(line)
        size += len(line) + 1
    return ["\n".join(chunk) for chunk in chunks if chunk]
