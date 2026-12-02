"""Building blocks for tests of retrieval and the lookup tool: a conversation whose first turn
states a fact, compacted so that turn is out of view, and readers for what the proxy added."""

from __future__ import annotations

import re
from typing import Any

import httpx

from tests.compacting import SUMMARY, answer, fold_reply, question, thinking, wait_for_background
from tests.conftest import RETRIEVAL_AND_LOOKUP_CONFIG, RETRIEVAL_CONFIG
from tests.conversations import SYSTEM, completion, conversation_of, reply, send, user
from tests.fakes import FakeLlamaServer

# The first turn states a fact no other turn mentions. Each message is 10 words, like the
# other turns (tests/compacting.py), so four turns compact and the first two leave the view.
RELAY_QUESTION = user("Which port should the relay listen on for clients now?")
RELAY_ANSWER = "The relay listens on port 8443 for every client connection."
ASK_RELAY = user("Remind me which port the relay listens on?")
# The fourth turn, unless a test gives its own: about the storage layer, like the two before it.
STORAGE_TURN = (question(4), answer(4)["content"])
BLOCK_START = "\n\n<from_earlier_in_this_conversation>"

# Retrieval with each user message searched on its own, so the question a test asks decides
# what matches (by default a message this short is searched with the reply before it, which
# the short-query test checks on RETRIEVAL_CONFIG).
ALONE_CONFIG = RETRIEVAL_CONFIG + "short_query_chars = 0\n"
# The same, with the lookup tool as well (on by default).
LOOKUP_CONFIG = RETRIEVAL_AND_LOOKUP_CONFIG + "short_query_chars = 0\n"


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


def passages(added: str) -> list[str]:
    """The labelled passages in a block of retrieved snippets, in order."""
    return re.findall(r"<passage .*?</passage>", added, re.DOTALL)
