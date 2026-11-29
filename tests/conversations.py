"""Building blocks for tests of managed conversations: messages, engine replies, and requests."""

from __future__ import annotations

from typing import Any

import httpx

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
