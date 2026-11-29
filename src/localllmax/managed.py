"""Managed conversations: the proxy, not the harness, decides what reaches the model.

The harness resends its whole history each turn. The proxy finds the new messages at its end,
then builds the prompt from the conversation's transcript instead, in the append-only layout
of ADR 0002: the system prompt with the global memory after it, then every earlier turn with
its thinking exactly as generated, then the new messages. (Core memory and the summary have
reserved places between the global memory and the turns; they arrive with compaction.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from localllmax.store import Store


class ConversationMismatch(ValueError):
    """The harness's history doesn't continue the stored conversation."""


@dataclass(frozen=True)
class ManagedTurn:
    """One request in a managed conversation: what the engine sees, and what to record."""

    conversation_id: str
    prompt: list[dict[str, Any]]
    # The harness's messages that are new this turn; they are recorded with the reply.
    new_messages: list[dict[str, Any]]


def plan_turn(store: Store, conversation_id: str, messages: list[dict[str, Any]]) -> ManagedTurn:
    stored = store.transcript(conversation_id) or []
    if len(messages) <= len(stored) or any(
        _as_harness_sees_it(kept) != _as_harness_sees_it(sent) for kept, sent in zip(stored, messages)
    ):
        raise ConversationMismatch(
            f"The messages don't continue conversation {conversation_id!r}: its {len(stored)} stored "
            "messages must be an exact prefix of them, followed by at least one new message."
        )
    new = messages[len(stored):]
    # The stored copies, not the harness's: they keep each reply's thinking word for word.
    return ManagedTurn(conversation_id, _with_global_memory([*stored, *new], store.global_memory()), new)


def record_turn(store: Store, turn: ManagedTurn, reply: dict[str, Any]) -> None:
    store.append(turn.conversation_id, [*turn.new_messages, reply])


GLOBAL_MEMORY_HEADER = "## About the user"


def _with_global_memory(history: list[dict[str, Any]], global_memory: str) -> list[dict[str, Any]]:
    """The history with the global memory at the end of the system prompt (one system message,
    which is all the Qwen3.8 template accepts)."""
    if not global_memory.strip():
        return history
    block = f"{GLOBAL_MEMORY_HEADER}\n\n{global_memory.strip()}"
    if history and history[0].get("role") == "system":
        system, rest = history[0], history[1:]
        content = system.get("content")
        if isinstance(content, list):
            merged: Any = [*content, {"type": "text", "text": f"\n\n{block}"}]
        else:
            merged = f"{content}\n\n{block}" if content else block
        return [{**system, "content": merged}, *rest]
    return [{"role": "system", "content": block}, *history]


def _as_harness_sees_it(message: dict[str, Any]) -> tuple[Any, ...]:
    """What a harness echoes back of a message: it may drop the reasoning, send null content
    as "", or split text into parts, none of which makes it a different message."""
    return (
        message.get("role"),
        _text(message.get("content")),
        [
            (call.get("id"), (call.get("function") or {}).get("name"), (call.get("function") or {}).get("arguments"))
            for call in message.get("tool_calls") or []
        ],
        message.get("tool_call_id"),
    )


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) and part.get("type") == "text" else json.dumps(part)
            for part in content
        )
    return json.dumps(content)
