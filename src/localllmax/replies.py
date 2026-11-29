"""Reading what the proxy watches out of engine replies, in either API's shape.

Chat Completions puts reasoning in `choices[0].delta.reasoning_content` (streamed) or
`choices[0].message.reasoning_content` (whole). Anthropic Messages puts it in `thinking_delta`
events (streamed) or `thinking` content blocks (whole), and names the completion in
`message_start`. The two shapes share no keys, so each function simply tries both."""

from __future__ import annotations

from typing import Any


def completion_id(payload: dict[str, Any]) -> str | None:
    """The engine's id for the completion, which its control endpoint looks generations up by."""
    message = payload.get("message") if payload.get("type") == "message_start" else payload
    found = message.get("id") if isinstance(message, dict) else None
    return found if isinstance(found, str) else None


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
