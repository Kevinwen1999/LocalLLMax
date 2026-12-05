"""Building blocks for tests of managed conversations: messages, engine replies, and requests."""

from __future__ import annotations

import re
from typing import Any

import httpx

from tests.fakes import parse_sse

SYSTEM = {"role": "system", "content": "You are a coding assistant."}
ASK = {"role": "user", "content": "Which database should the CLI use?"}


def user(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


def reply(content: str) -> dict[str, Any]:
    """A reply as harnesses echo it back: without its thinking."""
    return {"role": "assistant", "content": content}


def completion(content: str, reasoning: str, completion_id: str = "chatcmpl-1") -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
            }
        ],
    }


async def send(
    proxy: httpx.AsyncClient,
    conversation_id: str | None,
    messages: list[dict[str, Any]],
    *,
    model: str = "qwen3.8-managed",
    **extra: Any,
) -> httpx.Response:
    """A managed request; with no conversation id, the proxy matches the history instead."""
    return await proxy.post(
        "/v1/chat/completions",
        headers={} if conversation_id is None else {"X-Conversation-Id": conversation_id},
        json={"model": model, "messages": messages, **extra},
    )


async def transcript(proxy: httpx.AsyncClient, conversation_id: str) -> list[dict[str, Any]]:
    response = await proxy.get(f"/admin/conversations/{conversation_id}/transcript")
    assert response.status_code == 200
    messages: list[dict[str, Any]] = response.json()["messages"]
    return messages


async def contents(proxy: httpx.AsyncClient, conversation_id: str) -> list[Any]:
    """The content of each message in the conversation's transcript."""
    return [message["content"] for message in await transcript(proxy, conversation_id)]


async def conversation_details(proxy: httpx.AsyncClient, conversation_id: str) -> dict[str, Any]:
    response = await proxy.get(f"/admin/conversations/{conversation_id}")
    assert response.status_code == 200
    details: dict[str, Any] = response.json()
    return details


def conversation_of(response: httpx.Response) -> str:
    """The conversation a managed response says it belongs to."""
    assert response.status_code == 200, response.text
    return response.headers["X-Conversation-Id"]


def usage(prompt: int, completion_tokens: int) -> dict[str, int]:
    """Token counts as the engine reports them."""
    return {"prompt_tokens": prompt, "completion_tokens": completion_tokens, "total_tokens": prompt + completion_tokens}


def engine_event(
    delta: dict[str, Any] | None = None,
    finish: str | None = None,
    *,
    completion_id: str = "chatcmpl-r1",
    tokens: dict[str, int] | None = None,
) -> dict[str, Any]:
    """One event of a streamed reply from the engine."""
    event: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
    }
    if tokens is not None:
        event["usage"] = tokens
    return event


def thinking_events(reasoning: str, answer: str, *, completion_id: str = "chatcmpl-r1") -> list[dict[str, Any]]:
    """A streamed reply that thinks `reasoning`, a token (a word, to the fake engine) per event,
    then says `answer`."""
    return [
        *(engine_event({"reasoning_content": token}, completion_id=completion_id)
          for token in re.findall(r"\S+\s*", reasoning)),
        engine_event({"content": answer}, completion_id=completion_id),
        engine_event(finish="stop", completion_id=completion_id),
    ]


def events_of(body: bytes) -> list[dict[str, Any]]:
    """The JSON events of a streamed reply the harness got."""
    return [event for event in parse_sse(body) if isinstance(event, dict)]


def said(events: list[dict[str, Any]], field: str) -> str:
    """One delta field (content, reasoning_content) across the events, concatenated."""
    return "".join(e["choices"][0]["delta"].get(field) or "" for e in events if e.get("choices"))
