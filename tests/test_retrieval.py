"""Retrieval: once a managed conversation has been compacted, a new user message brings back
the out-of-view transcript messages that match it, as retrieved snippets after the user's text."""

from __future__ import annotations

import asyncio
import json
import logging
import re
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
from tests.conversations import SYSTEM, completion, conversation_details, conversation_of, reply, send, transcript, user
from tests.fakes import FakeLlamaServer

# The first turn states a fact no other turn mentions. Each message is 10 words, like the
# other turns (tests/compacting.py), so four turns compact and the first two leave the view.
RELAY_QUESTION = user("Which port should the relay listen on for clients now?")
RELAY_ANSWER = "The relay listens on port 8443 for every client connection."
ASK_RELAY = user("Remind me which port the relay listens on?")
# The fourth turn, unless a test gives its own: about the storage layer, like the two before it.
STORAGE_TURN = (question(4), answer(4)["content"])
BLOCK_START = "\n\n<from_earlier_in_this_conversation>"
# Close in meaning to the relay messages (by the fake embeddings, see `meanings`), but sharing
# no word with anything said or thought in the turns that leave the view.
ASK_FORWARDER = user("What number did our forwarder bind to?")
RELAY_MEANING = {"relay": 0, "forwarder": 0}

# Retrieval with each user message searched on its own, so the question a test asks decides
# what matches (by default a message this short is searched with the reply before it, which
# the short-query test checks on RETRIEVAL_CONFIG).
ALONE_CONFIG = RETRIEVAL_CONFIG + "short_query_chars = 0\n"
# Retrieval by keywords and by meaning: the embeddings upstream embeds the messages and queries.
HYBRID_CONFIG = ALONE_CONFIG + EMBEDDINGS_UPSTREAM


@pytest.fixture
async def proxy(tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer) -> AsyncIterator[httpx.AsyncClient]:
    """A managed proxy that compacts after a few short turns, with retrieval on (the default),
    and no embeddings upstream: keyword search only."""
    async with make_proxy(tmp_path, upstreams(engine, worker), config=ALONE_CONFIG) as client:
        yield client


@pytest.fixture
async def hybrid(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> AsyncIterator[httpx.AsyncClient]:
    """As `proxy`, with the embeddings upstream, whose fake ties the relay words together."""
    embeddings.meanings = RELAY_MEANING
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=HYBRID_CONFIG) as client:
        yield client


async def four_turns(
    proxy: httpx.AsyncClient,
    engine: FakeLlamaServer,
    relay_answer: str = RELAY_ANSWER,
    last_turn: tuple[dict[str, Any], str] = STORAGE_TURN,
) -> list[dict[str, Any]]:
    """Four turns of one conversation, the relay fact first, then three about the storage
    layer (or `last_turn` last); the history as the harness echoes it. The fourth passes the
    compaction trigger."""
    turns = [(RELAY_QUESTION, relay_answer), *((question(k), answer(k)["content"]) for k in (2, 3)), last_turn]
    history: list[dict[str, Any]] = [SYSTEM]
    for k, (asked, said) in enumerate(turns, start=1):
        history.append(asked)
        engine.reply_json(completion(said, thinking(k)))
        conversation_of(await send(proxy, None, history))
        history.append(reply(said))
    return history


async def compacted(
    proxy: httpx.AsyncClient,
    engine: FakeLlamaServer,
    worker: FakeLlamaServer,
    relay_answer: str = RELAY_ANSWER,
    last_turn: tuple[dict[str, Any], str] = STORAGE_TURN,
) -> list[dict[str, Any]]:
    """four_turns, compacted so the first two are out of view."""
    worker.reply_json(fold_reply(SUMMARY))
    history = await four_turns(proxy, engine, relay_answer, last_turn)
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
    async with make_proxy(tmp_path, upstreams(engine, worker), config=ALONE_CONFIG) as before:
        history = [*await compacted(before, engine, worker), ASK_RELAY]
        engine.reply_json(completion("Port 8443.", "Found it."))
        await send(before, None, history)
        retrieved = engine.requests[-1]["messages"][-1]
        history += [reply("Port 8443."), follow_up]
        engine.reply_json(completion("Good.", "Fine."))
        await send(before, None, history)
        next_turn = engine.requests[-1]["messages"]
    async with make_proxy(tmp_path, upstreams(engine, worker), config=ALONE_CONFIG) as after:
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
    # Both relay messages, and turn 2's question and answer by "the": all fit the allowance.
    assert "4 snippets" in line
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
    impatient = ALONE_CONFIG + "query_embedding_timeout_seconds = 0.05\n" + EMBEDDINGS_UPSTREAM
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
    config = ALONE_CONFIG + f"retrieval_relevance_floor = {floor}\n" + EMBEDDINGS_UPSTREAM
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


async def test_each_snippet_shows_its_role_and_how_many_turns_ago_it_was(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    engine.reply_json(completion("Port 8443.", "Found it."))

    # The relay turn was the first; this question starts the fifth.
    await send(proxy, None, [*history, ASK_RELAY])

    added = added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)
    assert f'<passage role="assistant" turns_ago="4">\n{RELAY_ANSWER}\n</passage>' in added
    assert f'<passage role="user" turns_ago="4">\n{RELAY_QUESTION["content"]}\n</passage>' in added


async def test_a_match_only_in_an_old_reply_s_thinking_brings_back_that_thinking_labelled_as_reasoning(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    # "options" is only ever in the replies' thinking.
    asked = user("What options came up?")
    engine.reply_json(completion("Several.", "Recall."))

    await send(proxy, None, [*history, asked])

    added = added_to(engine.requests[-1]["messages"][-1], asked)
    assert f'<passage role="assistant" kind="reasoning" turns_ago="4">\n{thinking(1)}\n</passage>' in added
    assert RELAY_ANSWER not in added


async def test_a_hit_inside_a_long_message_reaches_the_model_as_a_clip_around_the_match(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # The relay fact sits between two runs of words the question doesn't use.
    before = "Before settling it we compared alpha bravo charlie delta echo foxtrot golf hotel india juliet."
    after = "Afterwards we compared kilo lima mike november oscar papa quebec romeo sierra tango too."
    config = ALONE_CONFIG + "snippet_clip_chars = 120\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        history = await compacted(proxy, engine, worker, f"{before} {RELAY_ANSWER} {after}")
        engine.reply_json(completion("Port 8443.", "Found it."))

        await send(proxy, None, [*history, ASK_RELAY])

    added = added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)
    [clip] = re.findall(r'<passage role="assistant" turns_ago="4">\n(.*?)\n</passage>', added, re.DOTALL)
    assert RELAY_ANSWER in clip
    assert clip.startswith("…") and clip.endswith("…")
    assert len(clip) <= 122
    assert "alpha" not in clip and "tango" not in clip


def passages(added: str) -> list[str]:
    return re.findall(r"<passage .*?</passage>", added, re.DOTALL)


async def test_many_matching_hits_are_cut_to_the_token_allowance_best_first(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    """With the default allowance every hit fits; with a small one only the best do, until
    the next one wouldn't fit (sized at four characters a token)."""
    found = {}
    for allowance in (1000, 50):
        (tmp_path / str(allowance)).mkdir()
        # A clip window that fits the smaller allowance; every message here is shorter.
        config = ALONE_CONFIG + f"retrieval_allowance_tokens = {allowance}\nsnippet_clip_chars = 100\n"
        async with make_proxy(tmp_path / str(allowance), upstreams(engine, worker), config=config) as proxy:
            history = await compacted(proxy, engine, worker)
            engine.reply_json(completion("Port 8443.", "Found it."))
            await send(proxy, None, [*history, ASK_RELAY])
        found[allowance] = passages(added_to(engine.requests[-1]["messages"][-1], ASK_RELAY))

    every, cut = found[1000], found[50]
    assert len(every) > 3
    assert 0 < len(cut) < len(every)
    assert cut == every[: len(cut)]
    assert sum(map(len, cut)) <= 50 * 4 < sum(map(len, every[: len(cut) + 1]))


@pytest.mark.parametrize(("short_query_chars", "brought_back"), [(200, True), (5, False)])
async def test_a_short_user_message_is_searched_with_the_model_s_reply_before_it(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, short_query_chars: int, brought_back: bool
) -> None:
    # The fourth turn, the last before compaction, ends in the model offering a change.
    offering = (user("What should we change next in this tool, you think?"), "Shall I move the relay over to a new port?")
    # Nothing said in the turns out of view uses any of these words.
    agreed = user("Yes, do that.")
    config = RETRIEVAL_CONFIG + f"short_query_chars = {short_query_chars}\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        history = await compacted(proxy, engine, worker, last_turn=offering)
        engine.reply_json(completion("Moving it.", "Do it."))

        await send(proxy, None, [*history, agreed])

    added = added_to(engine.requests[-1]["messages"][-1], agreed)
    assert (RELAY_ANSWER in added) is brought_back


async def test_a_message_a_snippet_in_view_brought_back_is_not_retrieved_again_until_that_snippet_is_compacted_away(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    for _ in range(3):
        worker.reply_json(fold_reply(SUMMARY))
    history = [*await compacted(proxy, engine, worker), ASK_RELAY]
    engine.reply_json(completion("Port 8443.", "Found it."))
    conversation = conversation_of(await send(proxy, None, history))
    first = added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)
    await wait_for_background(proxy)
    # Turn 5's snippet, holding the relay messages, is still in view.
    assert (await conversation_details(proxy, conversation))["compacted_through"] <= len(history) - 1
    again = user("Which port did the relay listen on, again?")
    history += [reply("Port 8443."), again]
    engine.reply_json(completion("Still 8443.", "Same."))

    await send(proxy, None, history)
    repeated = added_to(engine.requests[-1]["messages"][-1], again)
    await wait_for_background(proxy)
    # Compaction has now folded turn 5 away, and its snippet with it.
    assert (await conversation_details(proxy, conversation))["compacted_through"] > 9
    once_more = user("And the relay port is what?")
    history += [reply("Still 8443."), once_more]
    engine.reply_json(completion("8443.", "Again."))
    await send(proxy, None, history)
    after_compaction = added_to(engine.requests[-1]["messages"][-1], once_more)

    assert RELAY_ANSWER in first
    assert RELAY_ANSWER not in repeated and RELAY_QUESTION["content"] not in repeated
    assert RELAY_ANSWER in after_compaction


async def test_a_short_user_message_keeps_its_own_words_after_a_long_reply(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # A reply with more distinct words than a query is searched for, none of them used earlier.
    long_offer = " ".join(f"option{i}" for i in range(80))
    agreed = user("Fine, relay it.")
    async with make_proxy(tmp_path, upstreams(engine, worker), config=RETRIEVAL_CONFIG) as proxy:
        history = await compacted(proxy, engine, worker, last_turn=(user("List the options, please."), long_offer))
        engine.reply_json(completion("Relaying.", "Ok."))

        await send(proxy, None, [*history, agreed])

    assert RELAY_ANSWER in added_to(engine.requests[-1]["messages"][-1], agreed)


async def test_a_message_the_snippet_of_a_request_pinned_in_view_brought_back_is_not_retrieved_again(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    for _ in range(3):
        worker.reply_json(fold_reply(SUMMARY))
    history = [*await compacted(proxy, engine, worker), ASK_RELAY]
    asked_at = len(history) - 1
    # A long agent turn answers it, compacted between its steps: the request stays pinned in view.
    for k in range(5, 9):
        engine.reply_json(step_reply(k))
        conversation = conversation_of(await send(proxy, None, history))
        history += [step(k), step_result(k)]
        await wait_for_background(proxy)
    assert (await conversation_details(proxy, conversation))["compacted_through"] > asked_at
    engine.reply_json(completion("Port 8443.", "Found it."))
    await send(proxy, None, history)
    pinned = engine.requests[-1]["messages"][1]
    again = user("Which port did the relay listen on, again?")
    history += [reply("Port 8443."), again]
    engine.reply_json(completion("Still 8443.", "Same."))

    await send(proxy, None, history)

    assert RELAY_ANSWER in added_to(pinned, ASK_RELAY)
    repeated = added_to(engine.requests[-1]["messages"][-1], again)
    assert RELAY_ANSWER not in repeated and RELAY_QUESTION["content"] not in repeated


async def test_regenerating_a_reply_that_had_snippets_sends_the_model_the_very_same_prompt(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_RELAY]
    engine.reply_json(completion("Port 8443.", "Found it."))
    parent = conversation_of(await send(proxy, None, history))
    first = engine.requests[-1]["messages"]
    await wait_for_background(proxy)
    engine.reply_json(completion("It is 8443.", "Again."))

    # The same history again: a branch sharing every message, the question with its snippets too.
    branch = conversation_of(await send(proxy, None, history))

    assert branch != parent
    assert BLOCK_START in first[-1]["content"]
    assert engine.requests[-1]["messages"] == first


async def test_a_branch_s_copies_of_its_parent_s_messages_carry_their_snippets(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # One snippet a turn, so the turns after the relay question still find something new.
    config = ALONE_CONFIG + "retrieval_allowance_tokens = 40\nsnippet_clip_chars = 100\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        history = [*await compacted(proxy, engine, worker), ASK_RELAY]
        engine.reply_json(completion("Port 8443.", "Found it."))
        await send(proxy, None, history)
        history.append(reply("Port 8443."))
        # The parent's next message, where the branch will part from it, gets snippets of its own.
        engine.reply_json(completion("Good.", "Fine."))
        await send(proxy, None, [*history, user("What did the storage layer answer say?")])
        parent_turn = engine.requests[-1]["messages"]
        await wait_for_background(proxy)
        edited = [*history, user("What did the storage layer question ask?")]
        engine.reply_json(completion("Noted.", "Ok."))

        await send(proxy, None, edited)
        branch_turn = engine.requests[-1]["messages"]
        # The branch's next turn reads its own stored copies.
        engine.reply_json(completion("Bye.", "Done."))
        await send(proxy, None, [*edited, reply("Noted."), user("Bye.")])
        next_branch_turn = engine.requests[-1]["messages"]

    assert BLOCK_START in parent_turn[-3]["content"]
    assert BLOCK_START in parent_turn[-1]["content"]
    assert branch_turn[:-1] == parent_turn[:-1]
    # The parent's snippets at the branch point stay the parent's: the branch has its own there.
    assert branch_turn[-1]["content"].count(BLOCK_START) == 1
    assert next_branch_turn[: len(parent_turn) - 1] == parent_turn[:-1]
    assert next_branch_turn[len(parent_turn) - 1] == branch_turn[-1]


async def test_compaction_folds_only_what_was_said_and_takes_the_snippets_away_with_their_message(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    for _ in range(5):
        worker.reply_json(fold_reply(SUMMARY))
    history = [*await compacted(proxy, engine, worker), ASK_RELAY]
    engine.reply_json(completion("Port 8443.", "Found it."))
    conversation = conversation_of(await send(proxy, None, history))
    turn_5_block = added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)
    history.append(reply("Port 8443."))
    await wait_for_background(proxy)
    # More turns, until compaction has taken turn 5, the question and its snippets, out of view.
    for k in range(6, 10):
        history.append(question(k))
        engine.reply_json(completion(answer(k)["content"], thinking(k)))
        await send(proxy, None, history)
        history.append(answer(k))
        await wait_for_background(proxy)
        if (await conversation_details(proxy, conversation))["compacted_through"] > 10:
            break
    assert (await conversation_details(proxy, conversation))["compacted_through"] > 10
    asks_back = user("What did I ask you to remind me of?")
    history.append(asks_back)
    engine.reply_json(completion("The relay port.", "Recall."))

    await send(proxy, None, history)

    folds = [json.dumps(request["messages"]) for request in worker.requests]
    [folding_turn_5] = [fold for fold in folds if ASK_RELAY["content"] in fold]
    assert "from_earlier_in_this_conversation" not in folding_turn_5 and "<passage" not in folding_turn_5
    # The snippets' own text: the relay answer, folded once already with turn 1, isn't folded again.
    assert RELAY_ANSWER in turn_5_block and RELAY_ANSWER not in folding_turn_5
    prompt = engine.requests[-1]["messages"]
    assert BLOCK_START in turn_5_block
    assert not [m for m in prompt if turn_5_block in str(m.get("content"))]
    # The folded question can be brought back like any other message: as it was asked.
    assert f'<passage role="user" turns_ago="2">\n{ASK_RELAY["content"]}\n</passage>' in added_to(prompt[-1], asks_back)


async def test_deleting_a_conversation_leaves_none_of_its_snippets_behind(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_RELAY]
    engine.reply_json(completion("Port 8443.", "Found it."))
    doomed = conversation_of(await send(proxy, None, history))
    assert BLOCK_START in engine.requests[-1]["messages"][-1]["content"]
    await wait_for_background(proxy)

    assert (await proxy.delete(f"/admin/conversations/{doomed}")).status_code == 200

    assert (await proxy.get(f"/admin/conversations/{doomed}")).status_code == 404
    # A new conversation under the same id, with a message where the old one had snippets.
    engine.reply_json(completion("Port 8443.", "Found it."))
    assert conversation_of(await send(proxy, doomed, history)) == doomed
    engine.reply_json(completion("Good.", "Fine."))
    await send(proxy, doomed, [*history, reply("Port 8443."), user("Thanks.")])
    assert engine.requests[-1]["messages"][len(history) - 1] == ASK_RELAY


async def test_the_admin_transcript_shows_a_turn_s_snippets_with_their_query_sources_and_scores(
    hybrid: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(hybrid, engine, worker), ASK_RELAY]
    engine.reply_json(completion("Port 8443.", "Found it."))
    conversation = conversation_of(await send(hybrid, None, history))
    block = added_to(engine.requests[-1]["messages"][-1], ASK_RELAY)

    response = (await hybrid.get(f"/admin/conversations/{conversation}/transcript")).json()

    # The transcript itself is still what was said.
    assert [m["content"] for m in response["messages"]] == [m["content"] for m in history] + ["Port 8443."]
    [addition] = response["additions"]
    assert addition["seq"] == len(history) - 1
    assert addition["kind"] == "retrieved_snippets"
    assert addition["query"] == ASK_RELAY["content"]
    assert f"\n\n{addition['text']}" == block
    snippets = addition["snippets"]
    assert [s["text"] for s in snippets] == passages(block)
    for snippet in snippets:
        source = snippet["source"]
        assert source["conversation_id"] == conversation
        assert response["messages"][source["seq"]]["content"] in snippet["text"]
    # Both relay messages, found by their words and by their meaning; best first.
    assert {response["messages"][s["source"]["seq"]]["content"] for s in snippets} == {
        RELAY_QUESTION["content"], RELAY_ANSWER
    }
    for snippet in snippets:
        scores = snippet["scores"]
        assert scores["rank_by_words"] in (1, 2) and scores["bm25"] > 0
        assert scores["rank_by_meaning"] in (1, 2) and scores["similarity"] == pytest.approx(1.0)
    assert snippets[0]["scores"]["fused"] >= snippets[1]["scores"]["fused"] > 0


async def test_messages_without_additions_show_none_in_the_admin_transcript(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer
) -> None:
    engine.reply_json(completion(RELAY_ANSWER, thinking(1)))
    conversation = conversation_of(await send(proxy, None, [SYSTEM, RELAY_QUESTION]))

    response = (await proxy.get(f"/admin/conversations/{conversation}/transcript")).json()

    assert response == {
        "conversation_id": conversation,
        "messages": [SYSTEM, RELAY_QUESTION, {**reply(RELAY_ANSWER), "reasoning_content": thinking(1)}],
        "additions": [],
    }
