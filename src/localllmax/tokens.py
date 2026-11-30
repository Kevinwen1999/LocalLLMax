"""Counting tokens exactly, the way the engine will see them: a request's prompt, or any text."""

from __future__ import annotations

from typing import Any

import httpx

# The request fields that change how the chat template renders the prompt.
RENDERING_FIELDS = ("tools", "chat_template_kwargs")


async def count_prompt_tokens(client: httpx.AsyncClient, engine_url: str, body: dict[str, Any]) -> int:
    """The chat template applied by the engine itself, then tokenized with the template's
    special tokens: exactly the prompt the engine would process."""
    rendering = {k: body[k] for k in ("messages", *RENDERING_FIELDS) if k in body}
    rendering["messages"] = _with_pending_tool_results(rendering.get("messages", []))
    applied = await client.post(f"{engine_url}/apply-template", json=rendering)
    applied.raise_for_status()
    tokens = await client.post(f"{engine_url}/tokenize", json={"content": applied.json()["prompt"]})
    tokens.raise_for_status()
    return len(tokens.json()["tokens"])


async def count_text_tokens(client: httpx.AsyncClient, engine_url: str, text: str, *, timeout: float) -> int:
    """The tokens the engine's tokenizer gives this text, with no template or special tokens."""
    tokens = await client.post(f"{engine_url}/tokenize", json={"content": text}, timeout=timeout)
    tokens.raise_for_status()
    return len(tokens.json()["tokens"])


def _with_pending_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A conversation recorded after an agent step ends on the assistant's tool calls. The engine
    takes a final assistant message as one to continue and refuses one with tool calls, so the
    count adds an empty result per call: the shape of the next request, which brings the results."""
    last = messages[-1] if messages else {}
    if last.get("role") != "assistant" or not last.get("tool_calls"):
        return messages
    results = [{"role": "tool", "tool_call_id": call.get("id", ""), "content": ""} for call in last["tool_calls"]]
    return [*messages, *results]
