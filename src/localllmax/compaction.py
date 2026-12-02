"""Compaction: keeping a managed conversation's prompt near its target size.

After each recorded turn, a background job counts the conversation's next prompt exactly. Past
the trigger, it removes the oldest messages from the model's view until the prompt is about the
target, has the worker model fold them (without their thinking) into the conversation's
summary and core memory, and saves a snapshot. For each durable fact in the removed messages,
the worker decides whether to add it to core memory, update the fact it changes, or delete one
it retracts. A small worker ignores the size limits it is told, so a summary over its budget is
condensed and a core memory past its cap is merged, by further worker passes. If the worker's
fold is unusable twice, the messages leave the view anyway, with the summary and core memory
as they were (issue #40); if the worker can't be reached, compaction waits for a later turn.
The transcript keeps every message word for word; only the point where the model's view
starts moves. The new layout takes effect from the next request, which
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
compact prose or bullet points, at most about {budget} words.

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
changed. Keep core memory to at most about {target} facts."""

CONDENSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}

CONDENSE_INSTRUCTIONS = """You are given the summary of the earlier part of a long conversation between a \
user and an AI assistant. It has grown too long. Rewrite it at about half its current length, \
and in no more than {budget} words. Keep \
what the assistant will need later: the user's goals and requirements, decisions made, names, \
numbers, dates, file paths and code identifiers, and anything still open or promised. Prefer \
specific facts over general description, and later facts over earlier ones they replaced. Drop \
repetition and anything superseded."""

CONSOLIDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {"type": "string"}}},
    "required": ["facts"],
    "additionalProperties": False,
}

CONSOLIDATE_INSTRUCTIONS = """You are given the core memory of a long conversation between a user and an AI \
assistant: numbered durable facts the assistant must never forget. It has grown too long. Return \
it as at most {target} facts, each in one short sentence. Merge facts about the same thing into \
one, drop facts that are passing details or that a later fact replaced, and keep names, \
decisions, constraints, numbers, dates and the user's preferences. Never drop a fact just to \
save room if it is still true and durable: merge it instead."""

class WorkerTask(NamedTuple):
    """One kind of job for the worker: its name, its instructions (with `{budget}` and
    `{target}` to fill in) and the JSON schema its reply must follow."""

    name: str
    instructions: str
    schema: dict[str, Any]


FOLD = WorkerTask("fold", FOLD_INSTRUCTIONS, FOLD_SCHEMA)
CONDENSE = WorkerTask("condense", CONDENSE_INSTRUCTIONS, CONDENSE_SCHEMA)
CONSOLIDATE = WorkerTask("consolidate", CONSOLIDATE_INSTRUCTIONS, CONSOLIDATE_SCHEMA)


class WorkerUnavailable(Exception):
    """The worker couldn't be reached, or refused the request: nothing is wrong with the
    conversation, so compaction waits for a later turn rather than giving up on the fold."""


# Tool results can be huge; the summary needs their gist, not every byte.
MAX_CHARS_PER_MESSAGE = 4000
# A worker reply that takes longer than this counts as the worker being unavailable.
WORKER_TIMEOUT_SECONDS = 300.0
# The real worker, asked to shorten a summary or core memory, sometimes hands it back
# unshortened (about one try in four); a few tries make that rare.
SHORTEN_ATTEMPTS = 3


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
        # What the proxy added to messages counts toward the prompt too (ADR 0006).
        additions = self._store.additions(conversation_id)

        async def size(through: int) -> int:
            view = model_view(
                stored, global_memory=global_memory, view=CompactedView(info.summary, through), additions=additions
            )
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

        try:
            folded = await self._fold(current, removed)
            if folded is None:
                log.warning("the worker could not fold conversation %s; trying once more", conversation_id)
                folded = await self._fold(current, removed)
        except WorkerUnavailable as exc:
            log.warning("the worker is unavailable (%r); conversation %s is compacted on a later turn", exc, conversation_id)
            return
        if folded is None:
            # The worker answered but its fold is unusable, twice. The transcript still has
            # every word, and the prompt must not grow on towards the context limit, so the
            # turns leave the view all the same (issue #40).
            if self._store.compact(conversation_id, replace(current, through=through), replacing=current):
                log.warning(
                    "conversation %s: %d messages taken out of view without folding; the summary and "
                    "core memory are as they were; prompt was %d tokens",
                    conversation_id,
                    len(removed),
                    before,
                )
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
        as the worker's context needs; None if the worker's fold is unusable. Raises
        WorkerUnavailable if the worker can't be reached."""
        start, deleted = len(view.core_memory), 0
        budget, cap = self._settings.summary_budget_words, self._settings.core_memory_max_facts
        for chunk in _chunks(_as_text(removed), self._settings.compaction_fold_chars):
            passed = await self._fold_pass(view, chunk)
            if passed is None:
                return None
            view, deleted_now = passed
            deleted += deleted_now
            # Shortened after every pass, so the next pass's input stays small; but only the
            # final result has to be within the limits.
            if _words(view.summary) > budget:
                view = await self._condense(view) or view
            if len(view.core_memory) > cap:
                view = await self._consolidate(view) or view
        if _words(view.summary) > _about(budget):
            log.warning("the folded summary is %d words, over its budget of %d", _words(view.summary), budget)
            return None
        if len(view.core_memory) > cap:
            log.warning("the folded core memory has %d facts, past its cap of %d", len(view.core_memory), cap)
            return None
        # One compaction is "at once", however many passes it takes.
        if _wipes(start, start - deleted):
            log.warning("rejecting a fold that would delete %d of %d core memory facts at once", deleted, start)
            return None
        return view

    async def _ask_worker(self, task: WorkerTask, content: str, *, attempt: int = 1) -> dict[str, Any] | None:
        """The worker's reply to one task, or None (logged) if the reply is unusable: cut off,
        not JSON, or not an object. Raises WorkerUnavailable if the worker can't be reached.
        A later attempt samples more freely, as the same input at the same temperature tends
        to come back the same."""
        instructions = task.instructions.replace("{budget}", str(self._settings.summary_budget_words)).replace(
            "{target}", str(self._settings.core_memory_target_facts)
        )
        request = {
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema", "json_schema": {"name": task.name, "schema": task.schema}},
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.3 if attempt == 1 else 0.8,
            "max_tokens": self._settings.worker_max_tokens,
        }
        try:
            reply = await self._client.post(
                f"{self._worker_url}/v1/chat/completions", json=request, timeout=WORKER_TIMEOUT_SECONDS
            )
            reply.raise_for_status()
        except httpx.HTTPError as exc:
            raise WorkerUnavailable(exc) from exc
        try:
            choice = reply.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                log.warning("the worker's %s was cut off at %d tokens", task.name, self._settings.worker_max_tokens)
                return None
            parsed = json.loads(choice["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("the worker's %s was not usable: %r", task.name, exc)
            return None
        if not isinstance(parsed, dict):
            log.warning("the worker's %s was not a JSON object: %r", task.name, parsed)
            return None
        return parsed

    async def _condense(self, view: CompactedView) -> CompactedView | None:
        """The view with its summary brought within budget by the worker; None if it couldn't."""
        budget = self._settings.summary_budget_words
        for attempt in range(1, SHORTEN_ATTEMPTS + 1):
            log.info("condensing a summary of %d words to its budget of %d (try %d)", _words(view.summary), budget, attempt)
            reply = await self._ask_worker(CONDENSE, view.summary, attempt=attempt)
            summary = reply.get("summary") if reply is not None else None
            if not isinstance(summary, str) or not summary.strip():
                log.warning("the worker's condensed summary was missing or empty")
            elif _words(summary) > _about(budget):
                log.warning("the condensed summary is still %d words, over its budget of %d", _words(summary), budget)
            else:
                return replace(view, summary=summary.strip())
        return None

    async def _consolidate(self, view: CompactedView) -> CompactedView | None:
        """The view with its core memory merged to within its cap by the worker; None if it
        couldn't, or if it would drop most of the facts at once."""
        before, cap, target = len(view.core_memory), self._settings.core_memory_max_facts, self._settings.core_memory_target_facts
        for attempt in range(1, SHORTEN_ATTEMPTS + 1):
            log.info("consolidating a core memory of %d facts to at most %d (try %d)", before, target, attempt)
            reply = await self._ask_worker(CONSOLIDATE, _numbered(view.core_memory), attempt=attempt)
            raw = reply.get("facts") if reply is not None else None
            if not isinstance(raw, list):
                log.warning("the worker's consolidated core memory was not a list of facts")
                continue
            facts = tuple(dict.fromkeys(fact.strip() for fact in raw if isinstance(fact, str) and fact.strip()))
            # The worker is asked for the target; anything within the cap will do.
            if len(facts) > cap:
                log.warning("the consolidated core memory still has %d facts, past its cap of %d", len(facts), cap)
            # Merging is meant to remove facts, so a wipe is measured against the target, not
            # the size it started from.
            elif _wipes(min(before, target), len(facts)):
                log.warning("rejecting a consolidation that leaves %d of %d facts", len(facts), before)
            else:
                return replace(view, core_memory=facts)
        return None

    async def _fold_pass(self, view: CompactedView, messages_text: str) -> tuple[CompactedView, int] | None:
        """One pass of the fold, and how many core memory facts it deleted outright; None if
        the worker's reply is unusable."""
        content = (
            f"Summary so far:\n{view.summary.strip() or '(none yet)'}\n\n"
            f"Core memory so far:\n{_numbered(view.core_memory) or '(none yet)'}\n\n"
            f"Messages to fold in:\n{messages_text}"
        )
        folded = await self._ask_worker(FOLD, content)
        if folded is None:
            return None
        summary, changes = folded.get("summary"), folded.get("changes")
        if not isinstance(summary, str) or not summary.strip():
            log.warning("the worker returned an empty summary")
            return None
        if not isinstance(changes, list):
            log.warning("the worker's core memory changes were not a list")
            return None
        parsed = [c for c in map(_parse_change, changes) if c is not None]
        # Facts removed outright: deleted, not also updated (that is a replacement), and existing.
        deletes = {c.number for c in parsed if c.action == "delete"}
        updates = {c.number for c in parsed if c.action == "update"}
        deleted = len((deletes - updates) & set(range(1, len(view.core_memory) + 1)))
        core_memory = _apply_changes(view.core_memory, parsed)
        return replace(view, summary=summary.strip(), core_memory=core_memory), deleted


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


def _words(text: str) -> int:
    return len(text.split())


def _about(budget: int) -> int:
    """The most words "about" `budget` allows: a model can't count words exactly."""
    return budget + budget // 10


def _numbered(facts: tuple[str, ...]) -> str:
    """Core memory as the worker sees it: one numbered fact per line."""
    return "\n".join(f"{number}. {fact}" for number, fact in enumerate(facts, start=1))


def _wipes(before: int, after: int) -> bool:
    """Whether going from `before` facts to `after` removes more than half of them, and at
    least 3, at once: a small worker does this by mistake (it once left 1 fact of many), while
    a user retracting a fact or two from a small core memory is real."""
    return after < before / 2 and before - after >= 3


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
