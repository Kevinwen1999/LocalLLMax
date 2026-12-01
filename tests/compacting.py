"""Building blocks for tests of compaction: a conversation's turns, sized for the fake engine's
word count, and the worker's replies."""

from __future__ import annotations

import json
from typing import Any

import httpx

from tests.conversations import SYSTEM, completion, conversation_of, send
from tests.fakes import FakeLlamaServer

SUMMARY = "The user is designing the storage layer of a CLI."


def question(k: int) -> dict[str, Any]:
    return {"role": "user", "content": f"Question {k} asks about the storage layer of this tool?"}


def answer(k: int) -> dict[str, Any]:
    """The reply as the harness echoes it: without its thinking."""
    return {"role": "assistant", "content": f"Answer {k} explains the storage layer of this tool clearly."}


def thinking(k: int) -> str:
    return f"Thinking {k} weighs the options for this storage layer here."


def fold_reply(summary: str = SUMMARY, *changes: dict[str, Any]) -> dict[str, Any]:
    """The worker's reply to one fold: the new summary, and its changes to the core memory."""
    return completion(json.dumps({"summary": summary, "changes": list(changes)}), "")


def condense_reply(summary: str) -> dict[str, Any]:
    """The worker's reply to a request to bring an over-long summary within its budget."""
    return completion(json.dumps({"summary": summary}), "")


def consolidate_reply(*facts: str) -> dict[str, Any]:
    """The worker's reply to a request to bring core memory back under its cap."""
    return completion(json.dumps({"facts": list(facts)}), "")


def add(fact: str) -> dict[str, Any]:
    return {"action": "add", "id": 0, "fact": fact}


def update(number: int, fact: str) -> dict[str, Any]:
    return {"action": "update", "id": number, "fact": fact}


def delete(number: int) -> dict[str, Any]:
    return {"action": "delete", "id": number, "fact": ""}


def step(k: int) -> dict[str, Any]:
    """One step of an agent turn, as the harness echoes it: a tool call, without its thinking."""
    return {
        "role": "assistant",
        "content": f"Step {k} reads the next file of this project now.",
        "tool_calls": [{"id": f"call_{k}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
    }


def step_result(k: int) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": f"call_{k}", "content": f"Result {k} shows the contents of the next file."}


def step_reply(k: int) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{k}",
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {**step(k), "reasoning_content": thinking(k)}}],
    }


async def converse(proxy: httpx.AsyncClient, engine: FakeLlamaServer, turns: range) -> str:
    """Run turns `turns` of one conversation (each answered by the fake engine); its id."""
    history: list[dict[str, Any]] = [SYSTEM]
    conversation = None
    for k in range(1, turns.stop):
        history.append(question(k))
        if k in turns:
            engine.reply_json(completion(answer(k)["content"], thinking(k)))
            conversation = conversation_of(await send(proxy, None, history))
        history.append(answer(k))
    assert conversation is not None
    return conversation


async def compact_twice(proxy: httpx.AsyncClient, engine: FakeLlamaServer) -> str:
    """Six turns of one conversation, compacted after the fourth and again after the sixth; its id."""
    conversation = await converse(proxy, engine, range(1, 5))
    await wait_for_background(proxy)
    await converse(proxy, engine, range(5, 7))
    await wait_for_background(proxy)
    return conversation


async def wait_for_background(proxy: httpx.AsyncClient) -> None:
    assert (await proxy.post("/admin/background/wait")).status_code == 200


async def snapshots(proxy: httpx.AsyncClient, conversation_id: str) -> list[dict[str, Any]]:
    response = await proxy.get(f"/admin/conversations/{conversation_id}/snapshots")
    assert response.status_code == 200
    found: list[dict[str, Any]] = response.json()["snapshots"]
    return found
