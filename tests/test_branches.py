"""Managed conversations without a header: recognised by their history, branching where it changes."""

from __future__ import annotations

from typing import Any

import httpx

from tests.conversations import (
    ASK,
    SYSTEM,
    completion,
    contents,
    conversation_details,
    conversation_of,
    send,
    transcript,
)
from tests.fakes import FakeLlamaServer


def reply(content: str) -> dict[str, Any]:
    """A reply as harnesses echo it back: without its reasoning."""
    return {"role": "assistant", "content": content}


def user(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


async def test_a_follow_up_without_a_header_continues_the_conversation_it_extends(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("Two tables.", "Keep it small."))

    first = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    second = conversation_of(await send(managed, None, [SYSTEM, ASK, reply("SQLite."), user("Schema?")]))

    assert second == first
    assert await contents(managed, first) == [
        SYSTEM["content"], ASK["content"], "SQLite.", "Schema?", "Two tables."
    ]
    # The prompt came from the transcript, thinking included.
    assert engine.requests[1]["messages"][2]["reasoning_content"] == "One file."


async def test_a_history_that_matches_no_conversation_starts_a_new_one(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("Use pathlib.", "Simple."))

    first = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    # Only the system prompt is shared: unrelated conversations often start with the same one.
    other = conversation_of(await send(managed, None, [SYSTEM, user("How do I join paths?")]))

    assert other != first
    assert (await conversation_details(managed, other))["parent_id"] is None
    assert engine.requests[1]["messages"] == [SYSTEM, user("How do I join paths?")]


async def test_regenerating_the_last_reply_creates_a_branch_and_leaves_the_parent_unchanged(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("DuckDB.", "Analytics."))

    parent = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    regenerated = conversation_of(await send(managed, None, [SYSTEM, ASK]))

    assert regenerated != parent
    assert (await contents(managed, parent))[-1] == "SQLite."
    assert len(await transcript(managed, parent)) == 3
    assert await contents(managed, regenerated) == [SYSTEM["content"], ASK["content"], "DuckDB."]
    branch = await conversation_details(managed, regenerated)
    assert (branch["parent_id"], branch["branch_point"]) == (parent, 2)
    assert engine.requests[1]["messages"] == [SYSTEM, ASK]


async def test_editing_an_earlier_user_message_creates_a_branch_at_that_message(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    for content, thinking in [("SQLite.", "One file."), ("Two tables.", "Small."), ("Use Alembic.", "Migrations.")]:
        engine.reply_json(completion(content, thinking))
    parent = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    await send(managed, None, [SYSTEM, ASK, reply("SQLite."), user("Schema?")])

    edited = conversation_of(await send(managed, None, [SYSTEM, ASK, reply("SQLite."), user("How do I migrate it?")]))

    assert edited != parent
    branch = await conversation_details(managed, edited)
    assert (branch["parent_id"], branch["branch_point"]) == (parent, 3)
    assert await contents(managed, edited) == [
        SYSTEM["content"], ASK["content"], "SQLite.", "How do I migrate it?", "Use Alembic."
    ]
    assert len(await transcript(managed, parent)) == 5
    # The shared turns reach the model as the parent recorded them, thinking included.
    assert engine.requests[2]["messages"][2] == {"role": "assistant", "content": "SQLite.", "reasoning_content": "One file."}


async def test_conversations_that_start_identically_are_told_apart_once_they_differ(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    for content in ["SQLite.", "Postgres.", "Add an index.", "Use a pool."]:
        engine.reply_json(completion(content, "Thinking."))

    first = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    second = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    first_next = conversation_of(await send(managed, None, [SYSTEM, ASK, reply("SQLite."), user("Speed?")]))
    second_next = conversation_of(await send(managed, None, [SYSTEM, ASK, reply("Postgres."), user("Connections?")]))

    assert (first_next, second_next) == (first, second)
    a, b = await transcript(managed, first), await transcript(managed, second)
    assert a[:2] == b[:2] == [SYSTEM, ASK]
    assert [m["content"] for m in a[2:]] == ["SQLite.", "Speed?", "Add an index."]
    assert [m["content"] for m in b[2:]] == ["Postgres.", "Connections?", "Use a pool."]


async def test_a_header_takes_precedence_over_prefix_matching(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("Two tables.", "Small."))
    matched = conversation_of(await send(managed, None, [SYSTEM, ASK]))

    named = conversation_of(await send(managed, "my-chat", [SYSTEM, ASK, reply("SQLite."), user("Schema?")]))

    assert named == "my-chat"
    assert len(await transcript(managed, matched)) == 3
    assert [m["content"] for m in await transcript(managed, "my-chat")][-1] == "Two tables."


async def test_the_admin_api_lists_conversations_with_their_parents(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("DuckDB.", "Analytics."))
    parent = conversation_of(await send(managed, None, [SYSTEM, ASK]))
    branch = conversation_of(await send(managed, None, [SYSTEM, ASK]))

    listed = (await managed.get("/admin/conversations")).json()["conversations"]

    assert [(c["id"], c["parent_id"], c["branch_point"], c["message_count"]) for c in listed] == [
        (parent, None, None, 3),
        (branch, parent, 2, 3),
    ]
    assert (await managed.get("/admin/conversations/nope")).status_code == 404


async def test_a_history_that_is_exactly_a_stored_conversation_is_refused(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    first = conversation_of(await send(managed, None, [SYSTEM, ASK]))

    # Ends on the recorded reply: there is nothing new to answer.
    response = await send(managed, None, [SYSTEM, ASK, reply("SQLite.")])

    assert response.status_code == 409
    assert first in response.json()["error"]["message"]
    assert len(engine.requests) == 1
    assert len((await managed.get("/admin/conversations")).json()["conversations"]) == 1


async def test_a_shared_developer_prompt_alone_does_not_make_a_branch(
    managed: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion("SQLite.", "One file."))
    engine.reply_json(completion("Use pathlib.", "Simple."))
    developer = {"role": "developer", "content": "Answer briefly."}

    conversation_of(await send(managed, None, [developer, ASK]))
    other = conversation_of(await send(managed, None, [developer, user("How do I join paths?")]))

    assert (await conversation_details(managed, other))["parent_id"] is None
