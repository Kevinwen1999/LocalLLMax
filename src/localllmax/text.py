"""Stored messages as plain text: what compaction folds, what the full-text index holds and
what gets embedded."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

# Characters per token, to size text without asking the engine (retrieval's snippets).
CHARS_PER_TOKEN = 4


def estimated_tokens(text: str) -> int:
    """About how many tokens the text takes, from its length."""
    return tokens_in_chars(len(text))


def tokens_in_chars(chars: int) -> int:
    """About how many tokens a text this many characters long takes."""
    return math.ceil(chars / CHARS_PER_TOKEN)


def message_text(content: Any) -> str:
    """A message's content as plain text: its text parts only (never thinking blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


class SearchableText(NamedTuple):
    """A transcript message as the full-text index holds it."""

    # What the message says: its text, then one line per tool call it makes.
    content: str
    # The reasoning the model generated before it, if any.
    thinking: str


def searchable_text(message: dict[str, Any]) -> SearchableText:
    lines = [message_text(message.get("content"))]
    for call in message.get("tool_calls") or []:
        function = (call.get("function") if isinstance(call, dict) else None) or {}
        lines.append(f"{function.get('name')}({function.get('arguments') or ''})")
    reasoning = message.get("reasoning_content")
    return SearchableText("\n".join(line for line in lines if line), reasoning if isinstance(reasoning, str) else "")
