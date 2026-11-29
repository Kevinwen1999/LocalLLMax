"""Reading what the proxy watches out of engine replies, in either API's shape.

Chat Completions puts reasoning in `choices[0].delta.reasoning_content` (streamed) or
`choices[0].message.reasoning_content` (whole). Anthropic Messages puts it in `thinking_delta`
events (streamed) or `thinking` content blocks (whole), and names the completion in
`message_start`. The two shapes share no keys, so each function simply tries both."""

from __future__ import annotations

from typing import Any


def completion_id(payload: dict[str, Any]) -> str | None:
    """The engine's id for the completion, which its control endpoint looks generations up by."""
    found = _message(payload).get("id")
    return found if isinstance(found, str) else None


def reported_usage(payload: dict[str, Any]) -> dict[str, Any]:
    """The token counts this payload reports, or {}. A Messages stream reports them in pieces
    (`message_start`, then `message_delta`), so callers merge what each event returns."""
    usage = _message(payload).get("usage")
    return usage if isinstance(usage, dict) else {}


def _message(payload: dict[str, Any]) -> dict[str, Any]:
    """The reply itself: a Messages stream wraps it in `message_start`; everything else is flat."""
    if payload.get("type") == "message_start":
        message = payload.get("message")
        return message if isinstance(message, dict) else {}
    return payload


def streamed_reasoning(event: dict[str, Any]) -> str:
    """The reasoning text one streamed event adds, or ""."""
    if event.get("type") == "content_block_delta":
        delta = event.get("delta")
        text = delta.get("thinking") if isinstance(delta, dict) and delta.get("type") == "thinking_delta" else None
    else:
        delta = _first_choice(event).get("delta")
        text = delta.get("reasoning_content") if isinstance(delta, dict) else None
    return text if isinstance(text, str) else ""


def whole_reasoning(payload: dict[str, Any]) -> str:
    """All the reasoning in a non-streamed reply, or ""."""
    if isinstance(content := payload.get("content"), list):
        return "".join(
            block["thinking"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "thinking" and isinstance(block.get("thinking"), str)
        )
    message = _first_choice(payload).get("message")
    text = message.get("reasoning_content") if isinstance(message, dict) else None
    return text if isinstance(text, str) else ""


def _first_choice(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}


def whole_message(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The assistant message of a non-streamed Chat Completions reply, as the engine sent it."""
    message = _first_choice(payload).get("message")
    return message if isinstance(message, dict) else None


class StreamedMessage:
    """Rebuilds the assistant message from a Chat Completions stream: content, reasoning and
    tool calls, each concatenated from its deltas."""

    def __init__(self) -> None:
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._tool_calls: dict[int, dict[str, Any]] = {}

    def observe(self, event: dict[str, Any]) -> None:
        delta = _first_choice(event).get("delta")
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
        call = self._tool_calls.setdefault(
            int(delta.get("index", len(self._tool_calls))), {"type": "function", "function": {"name": "", "arguments": ""}}
        )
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
