"""Counting a request's tokens exactly, the way the engine will see them."""

from __future__ import annotations

from typing import Any

import httpx

# The request fields that change how the chat template renders the prompt.
RENDERING_FIELDS = ("tools", "chat_template_kwargs")


async def count_prompt_tokens(client: httpx.AsyncClient, engine_url: str, body: dict[str, Any]) -> int:
    """The chat template applied by the engine itself, then tokenized with the template's
    special tokens: exactly the prompt the engine would process."""
    rendering = {k: body[k] for k in ("messages", *RENDERING_FIELDS) if k in body}
    applied = await client.post(f"{engine_url}/apply-template", json=rendering)
    applied.raise_for_status()
    tokens = await client.post(f"{engine_url}/tokenize", json={"content": applied.json()["prompt"]})
    tokens.raise_for_status()
    return len(tokens.json()["tokens"])
