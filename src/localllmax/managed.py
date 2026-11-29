"""Managed conversations: the proxy, not the harness, decides what reaches the model.

The harness resends its whole history each turn. The proxy finds the new messages at its end,
then builds the prompt from the conversation's transcript instead, in the append-only layout
of ADR 0002: the system prompt with the global memory after it, then every earlier turn with
its thinking exactly as generated, then the new messages. (Core memory and the summary have
reserved places between the global memory and the turns; they arrive with compaction.)
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from localllmax.replies import first_choice
from localllmax.store import Store


class ConversationMismatch(ValueError):
    """The harness's history doesn't continue the stored conversation."""


class ManagedTurn:
    """One request in a managed conversation: the prompt the engine sees, and the recording of
    the harness's new messages with the reply, once that reply is complete."""

    def __init__(self, store: Store, conversation_id: str, prompt: list[dict[str, Any]], new: list[dict[str, Any]]):
        self._store = store
        self.conversation_id = conversation_id
        self.prompt = prompt
        self._new = new
        self._streamed = StreamedMessage()

    def observe(self, event: dict[str, Any]) -> None:
        """Take one streamed event of the reply."""
        self._streamed.observe(event)

    def record_streamed(self) -> None:
        # A stream that broke off (an engine error event, no finish reason) isn't recorded: the
        # harness never got a whole reply, so it resends the turn.
        if self._streamed.finished:
            self._record(self._streamed.message())

    def record_whole(self, payload: dict[str, Any]) -> None:
        message = first_choice(payload).get("message")
        if isinstance(message, dict):
            self._record(message)

    def _record(self, reply: dict[str, Any]) -> None:
        self._store.append(self.conversation_id, [*self._new, reply])


def plan_turn(store: Store, conversation_id: str, messages: list[dict[str, Any]]) -> ManagedTurn:
    stored = store.transcript(conversation_id) or []
    if len(messages) <= len(stored) or any(
        _as_harness_sees_it(kept) != _as_harness_sees_it(sent) for kept, sent in zip(stored, messages)
    ):
        raise ConversationMismatch(
            f"The messages don't continue conversation {conversation_id!r}: its {len(stored)} stored "
            "messages must be a prefix of them, followed by at least one new message."
        )
    new = messages[len(stored):]
    # The stored copies, not the harness's: they keep each reply's thinking word for word.
    prompt = _with_global_memory([*stored, *new], store.global_memory())
    return ManagedTurn(store, conversation_id, prompt, new)


async def count_prompt_tokens(client: httpx.AsyncClient, engine_url: str, body: dict[str, Any]) -> int:
    """Exactly how many tokens the engine will see for this request: its chat template applied
    by the engine itself, then tokenized with the template's special tokens."""
    rendering = {k: body[k] for k in ("messages", "tools", "chat_template_kwargs") if k in body}
    applied = await client.post(f"{engine_url}/apply-template", json=rendering)
    applied.raise_for_status()
    tokens = await client.post(f"{engine_url}/tokenize", json={"content": applied.json()["prompt"]})
    tokens.raise_for_status()
    return len(tokens.json()["tokens"])


GLOBAL_MEMORY_HEADER = "## About the user"


def _with_global_memory(messages: list[dict[str, Any]], global_memory: str) -> list[dict[str, Any]]:
    """The messages with the global memory at the end of the system prompt (one system message,
    which is all the Qwen3.8 template accepts)."""
    if not global_memory.strip():
        return messages
    block = f"{GLOBAL_MEMORY_HEADER}\n\n{global_memory.strip()}"
    if messages and messages[0].get("role") == "system":
        system, rest = messages[0], messages[1:]
        content = system.get("content")
        if isinstance(content, list):
            merged: Any = [*content, {"type": "text", "text": f"\n\n{block}"}]
        else:
            merged = f"{content}\n\n{block}" if content else block
        return [{**system, "content": merged}, *rest]
    return [{"role": "system", "content": block}, *messages]


def _as_harness_sees_it(message: dict[str, Any]) -> tuple[Any, ...]:
    """What identifies a message when a harness echoes it back. Harnesses drop the reasoning,
    send null content as "", split text into parts, trim whitespace, re-serialise tool-call
    arguments and rewrite tool-call ids, none of which makes it a different message."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        calls.append((function.get("name"), _parsed(function.get("arguments"))))
    return (message.get("role"), _text(message.get("content")).strip(), calls)


def _parsed(arguments: Any) -> Any:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except ValueError:
            return arguments.strip()
    return arguments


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


class StreamedMessage:
    """Rebuilds the assistant message from a Chat Completions stream: content, reasoning and
    tool calls, each concatenated from its deltas."""

    def __init__(self) -> None:
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self.finished = False

    def observe(self, event: dict[str, Any]) -> None:
        choice = first_choice(event)
        if choice.get("finish_reason"):
            self.finished = True
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return
        if isinstance(delta.get("content"), str):
            self._content.append(delta["content"])
        if isinstance(delta.get("reasoning_content"), str):
            self._reasoning.append(delta["reasoning_content"])
        for call in delta.get("tool_calls") or []:
            if isinstance(call, dict):
                self._add_tool_call(call)

    def _add_tool_call(self, delta: dict[str, Any]) -> None:
        index = int(delta.get("index", len(self._tool_calls)))
        call = self._tool_calls.setdefault(index, {"type": "function", "function": {"name": "", "arguments": ""}})
        if delta.get("id"):
            call["id"] = delta["id"]
        function = delta.get("function") or {}
        call["function"]["name"] += function.get("name") or ""
        call["function"]["arguments"] += function.get("arguments") or ""

    def message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self._content)}
        if self._reasoning:
            message["reasoning_content"] = "".join(self._reasoning)
        if self._tool_calls:
            message["tool_calls"] = [
                {"id": call.get("id"), **{k: v for k, v in call.items() if k != "id"}}
                for _, call in sorted(self._tool_calls.items())
            ]
        return message
