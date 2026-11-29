"""Compaction: keeping a managed conversation's prompt near its target size.

After each recorded turn, a background job counts the conversation's next prompt exactly. Past
the trigger, it removes the oldest messages from the model's view until the prompt is about the
target, has the worker model fold them (without their thinking) into the conversation's
summary, and saves a snapshot. The transcript keeps every message word for word; only the point
where the model's view starts moves. The new layout takes effect from the next request, which
pays one full reprocess (ADR 0002). The harness never waits on any of this.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from localllmax.config import ManagedSettings
from localllmax.managed import message_text, model_view, system_prompt_length
from localllmax.store import CompactedView, Store
from localllmax.tokens import count_prompt_tokens

log = logging.getLogger("localllmax.compaction")

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}

SUMMARIZER_INSTRUCTIONS = """You maintain the running summary of a long conversation between a user and an AI assistant. \
The oldest messages are leaving the assistant's view; your summary is all it will keep of them.

Fold the messages you are given into the summary so far and return the new summary. Keep what \
the assistant will need later: the user's goals and requirements, decisions made and why, facts \
established, names, file paths, commands and code identifiers, and anything still open or \
promised. Where the messages change an earlier fact or decision, keep only the new one. Drop \
pleasantries and anything superseded. Write compact prose or bullet points, at most about 400 words."""

# Tool results can be huge; the summary needs their gist, not every byte.
MAX_CHARS_PER_MESSAGE = 4000
SUMMARY_MAX_TOKENS = 1500
# A summary that takes longer than this has failed; the next turn tries again.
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

        summary = await self._fold(current.summary, removed)
        if summary is None:
            return
        if self._store.compact(conversation_id, CompactedView(summary, through), replacing=current):
            log.info(
                "compacted conversation %s: %d messages folded into the summary; prompt was %d tokens",
                conversation_id,
                len(removed),
                before,
            )

    async def _fold(self, summary: str, removed: list[dict[str, Any]]) -> str | None:
        """The summary with the removed messages folded in, in as many passes as the worker's
        context needs; None if the worker couldn't write one."""
        for chunk in _chunks(_as_text(removed), self._settings.compaction_fold_chars):
            folded = await self._summarize(summary, chunk)
            if folded is None:
                return None
            summary = folded
        return summary

    async def _summarize(self, summary: str, messages_text: str) -> str | None:
        request = {
            "messages": [
                {"role": "system", "content": SUMMARIZER_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": f"Summary so far:\n{summary.strip() or '(none yet)'}\n\n"
                    f"Messages to fold in:\n{messages_text}",
                },
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "summary", "schema": SUMMARY_SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0.3,
            "max_tokens": SUMMARY_MAX_TOKENS,
        }
        try:
            reply = await self._client.post(
                f"{self._worker_url}/v1/chat/completions", json=request, timeout=WORKER_TIMEOUT_SECONDS
            )
            reply.raise_for_status()
            new_summary = json.loads(reply.json()["choices"][0]["message"]["content"])["summary"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("the worker could not write a summary; compaction skipped until the next turn: %r", exc)
            return None
        if not isinstance(new_summary, str) or not new_summary.strip():
            log.warning("the worker returned an empty summary; compaction skipped until the next turn")
            return None
        return new_summary.strip()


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
