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


def finish_reason(payload: dict[str, Any]) -> str | None:
    """Why the reply ended, if this payload says: Chat Completions' `finish_reason`, or Messages'
    `stop_reason` (a stream sends it in `message_delta`)."""
    if payload.get("type") == "message_delta":
        delta = payload.get("delta")
        found = delta.get("stop_reason") if isinstance(delta, dict) else None
    elif "stop_reason" in payload:
        found = payload["stop_reason"]
    else:
        found = first_choice(payload).get("finish_reason")
    return found if isinstance(found, str) else None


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
        delta = first_choice(event).get("delta")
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
    message = first_choice(payload).get("message")
    text = message.get("reasoning_content") if isinstance(message, dict) else None
    return text if isinstance(text, str) else ""


def first_choice(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}

