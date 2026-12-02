"""Retrieval: once a managed conversation has been compacted, a new user message brings back
the out-of-view transcript messages that match it, as retrieved snippets after the user's text."""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.compacting import (
    SUMMARY,
    answer,
    fold_reply,
    question,
    step,
    step_reply,
    step_result,
    thinking,
    wait_for_background,
)
from tests.conftest import COMPACTING_CONFIG, EMBEDDINGS_UPSTREAM, RETRIEVAL_CONFIG, make_proxy, upstreams
from tests.conversations import SYSTEM, completion, conversation_of, reply, send, transcript, user
from tests.fakes import FakeLlamaServer

# The first turn states a fact no other turn mentions. Each message is 10 words, like the
# other turns (tests/compacting.py), so four turns compact and the first two leave the view.
RELAY_QUESTION = user("Which port should the relay listen on for clients now?")
RELAY_ANSWER = "The relay listens on port 8443 for every client connection."
ASK_RELAY = user("Remind me which port the relay listens on?")
BLOCK_START = "\n\n<from_earlier_in_this_conversation>"
# Close in meaning to the relay messages (by the fake embeddings, see `meanings`), but sharing
# no word with anything said or thought in the turns that leave the view.
ASK_FORWARDER = user("What number did our forwarder bind to?")
RELAY_MEANING = {"relay": 0, "forwarder": 0}

# Retrieval by keywords and by meaning: the embeddings upstream embeds the messages and queries.
HYBRID_CONFIG = RETRIEVAL_CONFIG + EMBEDDINGS_UPSTREAM


@pytest.fixture
async def proxy(tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer) -> AsyncIterator[httpx.AsyncClient]:
    """A managed proxy that compacts after a few short turns, with retrieval on (the default),
    and no embeddings upstream: keyword search only."""
    async with make_proxy(tmp_path, upstreams(engine, worker), config=RETRIEVAL_CONFIG) as client:
        yield client


@pytest.fixture
async def hybrid(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> AsyncIterator[httpx.AsyncClient]:
    """As `proxy`, with the embeddings upstream, whose fake ties the relay words together."""
    embeddings.meanings = RELAY_MEANING
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=HYBRID_CONFIG) as client:
        yield client


async def four_turns(proxy: httpx.AsyncClient, engine: FakeLlamaServer) -> list[dict[str, Any]]:
    """Four turns of one conversation, the relay fact first, then three about the storage
    layer; the history as the harness echoes it. The fourth passes the compaction trigger."""
    turns = [(RELAY_QUESTION, RELAY_ANSWER), *((question(k), answer(k)["content"]) for k in range(2, 5))]
    history: list[dict[str, Any]] = [SYSTEM]
    for k, (asked, said) in enumerate(turns, start=1):
        history.append(asked)
        engine.reply_json(completion(said, thinking(k)))
        conversation_of(await send(proxy, None, history))
        history.append(reply(said))
    return history


async def compacted(proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer) -> list[dict[str, Any]]:
    """four_turns, compacted so the first two are out of view."""
    worker.reply_json(fold_reply(SUMMARY))
    history = await four_turns(proxy, engine)
    await wait_for_background(proxy)
    return history


def added_to(message: dict[str, Any], asked: dict[str, Any]) -> str:
    """What reached the model after the user's own text in this message."""
    content = message["content"]
    assert isinstance(content, str) and content.startswith(asked["content"])
    return content[len(asked["content"]):]


def retrieval_log(caplog: pytest.LogCaptureFixture) -> str:
    """The one line this turn's retrieval logged."""
    [line] = [r.getMessage() for r in caplog.records if r.name == "localllmax.retrieval"]
    return line


async def test_after_compaction_a_question_brings_back_the_out_of_view_message_it_matches(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))

    await send(proxy, None, [*history, ASK_RELAY])

    prompt = engine.requests[-1]["messages"]
    assert prompt[-1]["role"] == "user"
    added = added_to(prompt[-1], ASK_RELAY)
    assert added.startswith(BLOCK_START)
    assert added.endswith("</from_earlier_in_this_conversation>")
    assert RELAY_ANSWER in added


async def test_the_transcript_holds_only_what_the_harness_and_model_said(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))

    conversation = conversation_of(await send(proxy, None, [*history, ASK_RELAY]))

    kept = await transcript(proxy, conversation)
    assert kept[-2] == ASK_RELAY
    assert [m["content"] for m in kept] == [m["content"] for m in [*history, ASK_RELAY]] + ["Port 8443."]


async def test_a_message_still_in_view_is_never_retrieved(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))

    # "the" is in every turn, so only being in view keeps turns 3 and 4 out of the block.
    await send(proxy, None, [*history, ASK_RELAY])

    added = added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)
    assert RELAY_ANSWER in added
    for k in (3, 4):
        assert question(k)["content"] not in added
        assert answer(k)["content"] not in added


async def test_a_request_pinned_in_view_is_never_retrieved(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    worker.reply_json(fold_reply(SUMMARY))
    # One long agent turn, compacted between its steps: its request stays pinned in view.
    history: list[dict[str, Any]] = [SYSTEM, question(1)]
    for k in range(1, 5):
        engine.reply_json(step_reply(k))
        await send(proxy, None, history)
        history += [step(k), step_result(k)]
    await wait_for_background(proxy)
    engine.reply_json(completion("The files are read.", "Done."))
    await send(proxy, None, history)
    history.append(reply("The files are read."))
    asked = user("What did question 1 ask, and what did step 1 read?")
    engine.reply_json(completion("The storage layer.", "Recall."))

    await send(proxy, None, [*history, asked])

    prompt = engine.requests[-1]["messages"]
    assert prompt[1] == question(1)
    added = added_to(prompt[-1], asked)
    assert step(1)["content"] in added
    assert question(1)["content"] not in added


async def test_before_the_first_compaction_the_request_is_what_v1_sends(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion(RELAY_ANSWER, thinking(1)))
    await send(proxy, None, [SYSTEM, RELAY_QUESTION])
    engine.reply_json(completion("Port 8443.", "Found it."))

    await send(proxy, None, [SYSTEM, RELAY_QUESTION, reply(RELAY_ANSWER), ASK_RELAY])

    assert engine.requests[-1]["messages"] == [
        SYSTEM, RELAY_QUESTION, {**reply(RELAY_ANSWER), "reasoning_content": thinking(1)}, ASK_RELAY
    ]


async def test_a_request_ending_in_a_tool_result_gets_no_snippets(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    history.append(user("Read the relay config and tell me its port."))
    engine.reply_json(step_reply(5))
    await send(proxy, None, history)
    history += [step(5), step_result(5)]
    engine.reply_json(completion("Port 8443.", "Read it."))

    await send(proxy, None, history)

    assert engine.requests[-1]["messages"][-1] == step_result(5)


async def test_snippets_reach_the_model_byte_for_byte_on_later_turns_and_after_a_restart(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    follow_up = user("Thanks, that settles the relay.")
    after_restart = user("One more thing about the relay.")
    async with make_proxy(tmp_path, upstreams(engine, worker), config=RETRIEVAL_CONFIG) as before:
        history = [*await compacted(before, engine, worker), ASK_RELAY]
        engine.reply_json(completion("Port 8443.", "Found it."))
        await send(before, None, history)
        retrieved = engine.requests[-1]["messages"][-1]
        history += [reply("Port 8443."), follow_up]
        engine.reply_json(completion("Good.", "Fine."))
        await send(before, None, history)
        next_turn = engine.requests[-1]["messages"]
    async with make_proxy(tmp_path, upstreams(engine, worker), config=RETRIEVAL_CONFIG) as after:
        engine.reply_json(completion("Ask away.", "Sure."))
        await send(after, None, [*history, reply("Good."), after_restart])
        restarted = engine.requests[-1]["messages"]

    assert BLOCK_START in retrieved["content"]
    assert next_turn[-3] == retrieved
    assert restarted[-5] == retrieved
    # The prompt only grew: everything sent before, follow-up's snippets too, is sent again unchanged.
    assert restarted[: len(next_turn)] == next_turn


async def test_streamed_requests_get_snippets_and_keep_them(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_RELAY]
    engine.reply_stream(
        [
            {"id": "chatcmpl-9", "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"content": "Port 8443."}, "finish_reason": None}]},
            {"id": "chatcmpl-9", "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
    )
    response = await send(proxy, None, history, stream=True)
    assert response.status_code == 200
    retrieved = engine.requests[-1]["messages"][-1]
    engine.reply_json(completion("Good.", "Fine."))

    await send(proxy, None, [*history, reply("Port 8443."), user("Thanks.")])

    assert RELAY_ANSWER in added_to(retrieved, ASK_RELAY)
    assert engine.requests[-1]["messages"][-3] == retrieved


async def test_a_branch_searches_the_out_of_view_messages_it_shares_with_its_parent(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))
    parent = conversation_of(await send(proxy, None, [*history, ASK_RELAY]))
    edited = user("Which port does the relay listen on again?")
    engine.reply_json(completion("Still 8443.", "Same."))

    # Editing the question starts a branch after the shared, compacted turns.
    branch = conversation_of(await send(proxy, None, [*history, edited]))

    assert branch != parent
    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], edited)


async def test_a_compaction_that_ends_while_the_request_waits_for_the_slot_is_searched(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # The fourth turn passes the trigger; the worker takes a while to fold it.
    worker.reply_json(fold_reply(SUMMARY), delay=0.2)
    history = await four_turns(proxy, engine)
    # Another harness's generation holds the slot until well after the fold is done.
    engine.reply_json(completion("Hello.", ""), delay=0.5)
    engine.reply_json(completion("Port 8443.", "Found it."))
    other = asyncio.create_task(send(proxy, None, [user("Say hello.")], model="qwen3.8-passthrough"))
    await asyncio.sleep(0.05)

    # Not compacted yet when it arrives, so there is nothing out of view to search then.
    await send(proxy, None, [*history, ASK_RELAY])
    await other

    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)


async def test_with_retrieval_off_the_request_is_what_v1_sends(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    async with make_proxy(tmp_path, upstreams(engine, worker), config=COMPACTING_CONFIG) as proxy:
        history = await compacted(proxy, engine, worker)
        engine.reply_json(completion("Port 8443.", "Found it."))

        await send(proxy, None, [*history, ASK_RELAY])

    assert engine.requests[-1]["messages"][-1] == ASK_RELAY


async def test_each_retrieval_logs_its_query_hits_tokens_added_and_time(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    history = await compacted(proxy, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))
    caplog.set_level(logging.INFO, logger="localllmax.retrieval")

    conversation = conversation_of(await send(proxy, None, [*history, ASK_RELAY]))

    line = retrieval_log(caplog)
    assert conversation in line
    assert repr(ASK_RELAY["content"]) in line
    assert "3 snippets" in line
    assert "tokens added" in line and " ms" in line


async def test_a_question_close_in_meaning_brings_back_a_message_it_shares_no_word_with(
    hybrid: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(hybrid, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))

    await send(hybrid, None, [*history, ASK_FORWARDER])

    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], ASK_FORWARDER)


async def test_the_query_is_embedded_as_a_search_query(
    hybrid: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    history = await compacted(hybrid, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))

    await send(hybrid, None, [*history, ASK_FORWARDER])

    assert f"search_query: {ASK_FORWARDER['content']}" in embeddings.embedded_inputs


async def test_a_slow_embeddings_upstream_leaves_retrieval_to_keywords_and_says_so(
    tmp_path: Path,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    embeddings: FakeLlamaServer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    impatient = RETRIEVAL_CONFIG + "query_embedding_timeout_seconds = 0.05\n" + EMBEDDINGS_UPSTREAM
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=impatient) as proxy:
        history = await compacted(proxy, engine, worker)
        embeddings.embeddings_delay = 0.5
        engine.reply_json(completion("Port 8443.", "Found it."))
        caplog.set_level(logging.INFO, logger="localllmax.retrieval")

        response = await send(proxy, None, [*history, ASK_RELAY])
        embeddings.embeddings_delay = 0.0

    assert response.status_code == 200
    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)
    assert "none by meaning (the embeddings upstream took longer than 50 ms)" in retrieval_log(caplog)


async def test_a_down_embeddings_upstream_leaves_retrieval_to_keywords_and_says_so(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    # Configured, but nothing answers there.
    async with make_proxy(tmp_path, upstreams(engine, worker), config=HYBRID_CONFIG) as proxy:
        history = await compacted(proxy, engine, worker)
        engine.reply_json(completion("Port 8443.", "Found it."))
        caplog.set_level(logging.INFO, logger="localllmax.retrieval")

        response = await send(proxy, None, [*history, ASK_RELAY])

    assert response.status_code == 200
    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)
    assert "none by meaning (the embeddings upstream at http://embeddings.fake is unavailable" in retrieval_log(caplog)


@pytest.mark.parametrize(("floor", "brought_back"), [(0.6, True), (0.8, False)])
async def test_a_hit_less_similar_to_the_question_than_the_relevance_floor_is_not_added(
    tmp_path: Path,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    embeddings: FakeLlamaServer,
    floor: float,
    brought_back: bool,
) -> None:
    # The question is half about the relay: its embedding's similarity to the relay messages' is 0.71.
    embeddings.meanings = {**RELAY_MEANING, "bind": 1}
    config = RETRIEVAL_CONFIG + f"retrieval_relevance_floor = {floor}\n" + EMBEDDINGS_UPSTREAM
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=config) as proxy:
        history = await compacted(proxy, engine, worker)
        engine.reply_json(completion("Port 8443.", "Found it."))

        await send(proxy, None, [*history, ASK_FORWARDER])

    assert (RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], ASK_FORWARDER)) is brought_back


async def test_a_question_about_nothing_earlier_adds_no_block_even_where_its_words_match(
    hybrid: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(hybrid, engine, worker)
    # "the" is in every turn, but by meaning the question is far from all of them.
    unrelated = user("Is the weather nice today?")
    engine.reply_json(completion("Probably.", "No idea."))

    await send(hybrid, None, [*history, unrelated])

    assert engine.requests[-1]["messages"][-1] == unrelated


async def test_without_sqlite_vec_a_question_close_in_meaning_is_matched_against_the_stored_embeddings(
    tmp_path: Path,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    embeddings: FakeLlamaServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)
    embeddings.meanings = RELAY_MEANING
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=HYBRID_CONFIG) as proxy:
        history = await compacted(proxy, engine, worker)
        engine.reply_json(completion("Port 8443.", "Found it."))

        await send(proxy, None, [*history, ASK_FORWARDER])

    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], ASK_FORWARDER)


async def test_a_message_not_yet_embedded_can_still_be_found_by_keyword(
    hybrid: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> None:
    # The embeddings upstream fails the relay answer, so it stays unembedded.
    embeddings.refused_text = "8443"
    history = await compacted(hybrid, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))

    await send(hybrid, None, [*history, ASK_RELAY])

    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)


@pytest.mark.parametrize(
    ("asked", "logged"),
    [
        # Both relay messages match by their words and by their meaning; nothing else clears the floor.
        (ASK_RELAY, "rankings: by words 2 hits, by meaning 2 hits; 2 snippets (2 found by words, 2 by meaning)"),
        (ASK_FORWARDER, "rankings: by words 0 hits, by meaning 2 hits; 2 snippets (0 found by words, 2 by meaning)"),
    ],
)
async def test_the_retrieval_log_line_shows_which_rankings_found_the_snippets(
    hybrid: httpx.AsyncClient,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    caplog: pytest.LogCaptureFixture,
    asked: dict[str, Any],
    logged: str,
) -> None:
    history = await compacted(hybrid, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))
    caplog.set_level(logging.INFO, logger="localllmax.retrieval")

    await send(hybrid, None, [*history, asked])

    assert logged in retrieval_log(caplog)
