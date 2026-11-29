"""Compaction: keeping a managed conversation's prompt near its target size.

After each recorded turn, a background job counts the conversation's next prompt exactly. Past
the trigger, it removes the oldest whole turns from the model's view until the prompt is about
the target, has the worker model fold them (without their thinking) into the conversation's
summary, and saves a snapshot. The transcript keeps every message word for word; only the point
where the model's view starts moves. The new layout takes effect from the next request, which
pays one full reprocess (ADR 0002). The harness never waits on any of this.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from localllmax.config import ManagedSettings
from localllmax.managed import model_view, system_prompt_length
from localllmax.store import Store

log = logging.getLogger("localllmax.compaction")

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}

SUMMARIZER_INSTRUCTIONS = """You maintain the running summary of a long conversation between a user and an AI assistant. \
The oldest turns are leaving the assistant's view; your summary is all it will keep of them.

Fold the turns you are given into the summary so far and return the new summary. Keep what the \
assistant will need later: the user's goals and requirements, decisions made and why, facts \
established, names, file paths, commands and code identifiers, and anything still open or \
promised. Where the turns change an earlier fact or decision, keep only the new one. Drop \
pleasantries and anything superseded. Write compact prose or bullet points, at most about 400 words."""

# Tool results can be huge; the summary needs their gist, not every byte.
MAX_CHARS_PER_MESSAGE = 4000
SUMMARY_MAX_TOKENS = 1500


async def count_prompt_tokens(client: httpx.AsyncClient, engine_url: str, body: dict[str, Any]) -> int:
    """Exactly how many tokens the engine will see for this request: its chat template applied
    by the engine itself, then tokenized with the template's special tokens."""
    rendering = {k: body[k] for k in ("messages", "tools", "chat_template_kwargs") if k in body}
    applied = await client.post(f"{engine_url}/apply-template", json=rendering)
    applied.raise_for_status()
    tokens = await client.post(f"{engine_url}/tokenize", json={"content": applied.json()["prompt"]})
    tokens.raise_for_status()
    return len(tokens.json()["tokens"])


class Compactor:
    def __init__(self, store: Store, client: httpx.AsyncClient, settings: ManagedSettings, worker_url: str) -> None:
        self._store = store
        self._client = client
        self._settings = settings
        self._worker_url = worker_url

    async def compact_if_needed(self, conversation_id: str, engine_url: str) -> None:
        """Compact the conversation if its next prompt would be past the trigger."""
        info = self._store.conversation(conversation_id)
        stored = self._store.transcript(conversation_id)
        if info is None or stored is None:
            return
        global_memory = self._store.global_memory()

        async def size(compacted_through: int) -> int:
            view = model_view(
                stored, global_memory=global_memory, summary=info.summary, compacted_through=compacted_through
            )
            return await count_prompt_tokens(self._client, engine_url, {"messages": view})

        before = await size(info.compacted_through)
        if before <= self._settings.compaction_trigger_tokens:
            return
        starts = _turn_starts(stored, info.compacted_through)
        if len(starts) < 2:
            log.warning("conversation %s is %d tokens in a single turn; nothing to compact", conversation_id, before)
            return
        # The fewest oldest turns to remove (always keeping the latest) that bring the prompt
        # under the target; the new summary takes about the old one's room.
        low, high = 1, len(starts) - 1
        while low < high:
            middle = (low + high) // 2
            if await size(starts[middle]) <= self._settings.compaction_target_tokens:
                high = middle
            else:
                low = middle + 1
        through = starts[low]
        removed = stored[starts[0]:through]

        summary = await self._summarize(info.summary, removed)
        if summary is None:
            return
        if self._store.compact(conversation_id, was_through=info.compacted_through, through=through, summary=summary):
            log.info(
                "compacted conversation %s: %d messages folded into the summary; prompt was %d tokens",
                conversation_id,
                len(removed),
                before,
            )

    async def _summarize(self, summary: str, removed: list[dict[str, Any]]) -> str | None:
        """The new summary from the worker model, or None if it couldn't write one."""
        request = {
            "messages": [
                {"role": "system", "content": SUMMARIZER_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": f"Summary so far:\n{summary.strip() or '(none yet)'}\n\n"
                    f"Turns to fold in:\n{_as_text(removed)}",
                },
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "summary", "schema": SUMMARY_SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.3,
            "max_tokens": SUMMARY_MAX_TOKENS,
        }
        try:
            reply = await self._client.post(f"{self._worker_url}/v1/chat/completions", json=request)
            reply.raise_for_status()
            content = reply.json()["choices"][0]["message"]["content"]
            new_summary = json.loads(content)["summary"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("the worker could not write a summary; compaction skipped until the next turn: %r", exc)
            return None
        if not isinstance(new_summary, str) or not new_summary.strip():
            log.warning("the worker returned an empty summary; compaction skipped until the next turn")
            return None
        return new_summary.strip()


def _turn_starts(stored: list[dict[str, Any]], compacted_through: int) -> list[int]:
    """Where each turn in view starts. A turn runs from a user message to the next one, so a
    tool call is never parted from its result."""
    first = max(system_prompt_length(stored), compacted_through)
    starts = [i for i in range(first, len(stored)) if stored[i].get("role") == "user"]
    if first < len(stored) and (not starts or starts[0] != first):
        starts.insert(0, first)
    return starts


def _as_text(messages: list[dict[str, Any]]) -> str:
    """The turns as plain text for the summarizer, without their thinking."""
    lines = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        text = content if isinstance(content, str) else json.dumps(content) if content else ""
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
    return "\n".join(lines)


class BackgroundJobs:
    """Work that runs after a reply has gone back to the harness, at most one pending job per key."""

    def __init__(self) -> None:
        self._pending: dict[str, asyncio.Task[None]] = {}

    def schedule(self, key: str, job: Callable[[], Awaitable[None]]) -> None:
        if key in self._pending:
            return  # the next turn schedules again if it's still needed

        async def run() -> None:
            try:
                await job()
            except Exception:
                log.exception("background job %s failed", key)
            finally:
                self._pending.pop(key, None)

        self._pending[key] = asyncio.create_task(run())

    async def wait(self) -> None:
        """Until no job is pending (jobs may schedule others)."""
        while self._pending:
            await asyncio.gather(*self._pending.values())
