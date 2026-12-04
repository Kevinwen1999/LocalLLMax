"""The lookup tool (ADR 0007): from a managed conversation's first compaction on, the proxy
offers the model a tool to search the out-of-view transcript, answers its calls itself within
the reply, and keeps them from the harness."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.compacting import SUMMARY, answer, fold_reply, question, wait_for_background
from tests.conftest import client_for, make_app, make_proxy, upstreams
from tests.conversations import (
    completion,
    conversation_of,
    engine_event,
    events_of,
    reply,
    said,
    send,
    transcript,
    usage,
    user,
)
from tests.fakes import FakeLlamaServer, parse_sse
from tests.harness import LeavingHarness
from tests.retrieving import ALONE_CONFIG, ASK_RELAY, LOOKUP_CONFIG, RELAY_ANSWER, compacted
from tests.samples import LOOPING

LOOKUP = "lookup_earlier_conversation"
LIMIT_REACHED = "lookup limit reached; answer from what you have"
# A harness's own tool, offered on every request of these tests.
READ_FILE = {
    "type": "function",
    "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
}
# Neither relay message holds any word of this, so retrieval brings nothing back for it.
ASK_AGAIN = user("Continue, please?")
# The model's answer after looking the relay up.
LOOKED_UP_ANSWER = "The relay listens on 8443."


@pytest.fixture
async def proxy(tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer) -> AsyncIterator[httpx.AsyncClient]:
    """A managed proxy that compacts after a few short turns; retrieval and the lookup tool on,
    as by default."""
    async with make_proxy(tmp_path, upstreams(engine, worker), config=LOOKUP_CONFIG) as client:
        yield client


def calls(*calls: tuple[str, str, dict[str, Any]], thought: str = "Let me look.", tokens: int = 5) -> dict[str, Any]:
    """The engine's reply calling tools: (call id, tool name, arguments) for each."""
    tool_calls = [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        for call_id, name, arguments in calls
    ]
    return {
        "id": "chatcmpl-lookup",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": "", "reasoning_content": thought, "tool_calls": tool_calls},
            }
        ],
        "usage": usage(100, tokens),
    }


def lookup(query: str, call_id: str = "call_lookup_1") -> tuple[str, str, dict[str, Any]]:
    return (call_id, LOOKUP, {"query": query})


def answered(content: str, tokens: int = 7) -> dict[str, Any]:
    return {**completion(content, "Now I know."), "usage": usage(120, tokens)}


def offered(request: dict[str, Any]) -> list[str]:
    """The names of the tools a request to the engine offered."""
    return [tool["function"]["name"] for tool in request.get("tools") or []]


async def test_the_lookup_tool_is_offered_from_the_first_compaction_on_with_or_without_harness_tools(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = await compacted(proxy, engine, worker)
    before_compaction = list(engine.requests)
    engine.reply_json(completion("Port 8443.", "Found it."))
    await send(proxy, None, [*history, ASK_RELAY])
    history += [ASK_RELAY, reply("Port 8443.")]
    engine.reply_json(completion("Reading.", "Fine."))

    await send(proxy, None, [*history, user("Read the config.")], tools=[READ_FILE])

    assert [offered(request) for request in before_compaction] == [[]] * 4
    without_harness_tools, with_harness_tools = engine.requests[-2:]
    assert offered(without_harness_tools) == [LOOKUP]
    assert offered(with_harness_tools) == ["read_file", LOOKUP]
    [tool] = [t for t in with_harness_tools["tools"] if t["function"]["name"] == LOOKUP]
    assert tool["function"]["parameters"]["required"] == ["query"]
    assert tool["function"]["parameters"]["properties"]["query"]["type"] == "string"


async def test_a_lookup_then_an_answer_reaches_the_harness_as_one_reply_with_usage_summed(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json(calls(lookup("relay port"), tokens=5))
    engine.reply_json(answered(LOOKED_UP_ANSWER, tokens=7))

    response = await send(proxy, None, history)

    assert response.status_code == 200
    payload = response.json()
    message = payload["choices"][0]["message"]
    assert message["content"] == LOOKED_UP_ANSWER
    assert "tool_calls" not in message
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert payload["usage"] == usage(100 + 120, 5 + 7)
    # One reply, named as its first round was, as a streamed reply's events are.
    assert payload["id"] == "chatcmpl-lookup"
    assert LOOKUP not in json.dumps(payload)


async def test_the_second_round_shows_the_model_its_hidden_call_and_a_result_in_snippet_format(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json(calls(lookup("relay port")))
    engine.reply_json(answered(LOOKED_UP_ANSWER))

    await send(proxy, None, history)

    first_round, second_round = (request["messages"] for request in engine.requests[-2:])
    call, result = second_round[len(first_round):]
    assert second_round[: len(first_round)] == first_round
    assert call["role"] == "assistant"
    assert [c["function"]["name"] for c in call["tool_calls"]] == [LOOKUP]
    assert call["reasoning_content"] == "Let me look."
    assert result["role"] == "tool" and result["tool_call_id"] == "call_lookup_1"
    assert result["content"].startswith("<from_earlier_in_this_conversation>")
    assert f'<passage role="assistant" turns_ago="4">\n{RELAY_ANSWER}\n</passage>' in result["content"]
    assert LOOKUP in offered(engine.requests[-1])


async def test_a_lookup_that_finds_nothing_says_so_plainly(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json(calls(lookup("zebra")))
    engine.reply_json(answered("Nothing about zebras."))

    await send(proxy, None, history)

    result = engine.requests[-1]["messages"][-1]
    assert result["role"] == "tool"
    assert result["content"] == "Nothing earlier in this conversation matches 'zebra'."


async def test_a_message_mixing_a_lookup_and_a_harness_call_reaches_the_harness_only_as_regenerated(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json(calls(("call_discarded", "read_file", {"path": "old.toml"}), lookup("relay port")))
    engine.reply_json(calls(("call_kept", "read_file", {"path": "relay.toml"})))

    payload = (await send(proxy, None, history, tools=[READ_FILE])).json()

    message = payload["choices"][0]["message"]
    assert [c["id"] for c in message["tool_calls"]] == ["call_kept"]
    assert payload["choices"][0]["finish_reason"] == "tool_calls"
    assert "call_discarded" not in json.dumps(payload) and "old.toml" not in json.dumps(payload)
    # The model's view kept only the lookup of the mixed message: the harness call never ran.
    hidden_call = engine.requests[-1]["messages"][-2]
    assert [c["id"] for c in hidden_call["tool_calls"]] == ["call_lookup_1"]


async def test_a_fourth_lookup_in_one_reply_gets_the_limit_message(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    for k in range(1, 5):
        engine.reply_json(calls(lookup(f"relay attempt {k}", f"call_lookup_{k}")))
    engine.reply_json(answered("Port 8443."))

    payload = (await send(proxy, None, history)).json()

    assert payload["choices"][0]["message"]["content"] == "Port 8443."
    results = [m for m in engine.requests[-1]["messages"] if m.get("role") == "tool"]
    assert [r["tool_call_id"] for r in results] == [f"call_lookup_{k}" for k in range(1, 5)]
    assert all(r["content"] != LIMIT_REACHED for r in results[:3])
    assert results[3]["content"] == LIMIT_REACHED


async def test_the_next_request_shows_the_model_the_lookup_rounds_back_in_place(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json(calls(lookup("relay port")))
    engine.reply_json(answered(LOOKED_UP_ANSWER))
    conversation = conversation_of(await send(proxy, None, history))
    second_round = engine.requests[-1]["messages"]
    # The harness's history has the reply, and no trace of the lookup.
    history += [reply(LOOKED_UP_ANSWER), user("Thanks.")]
    engine.reply_json(completion("You're welcome.", "Polite."))

    await send(proxy, None, history)

    next_request = engine.requests[-1]["messages"]
    assert next_request[: len(second_round)] == second_round
    assert next_request[len(second_round)]["content"] == LOOKED_UP_ANSWER
    # The transcript is still only what the harness and the model said.
    assert [m["content"] for m in await transcript(proxy, conversation)][-4:] == [
        "Continue, please?",
        LOOKED_UP_ANSWER,
        "Thanks.",
        "You're welcome.",
    ]


async def looked_up(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """A compacted conversation whose fifth turn the model answered after one lookup: its id,
    the harness's history (ending in that answer), and the model's view of the second round."""
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json(calls(lookup("relay port")))
    engine.reply_json(answered(LOOKED_UP_ANSWER))
    conversation = conversation_of(await send(proxy, None, history))
    return conversation, [*history, reply(LOOKED_UP_ANSWER)], engine.requests[-1]["messages"]


async def test_a_branch_s_copies_of_its_parent_s_messages_carry_their_lookup_rounds(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    parent, history, second_round = await looked_up(proxy, engine, worker)
    await wait_for_background(proxy)
    engine.reply_json(completion("Glad to help.", "Ok."))
    await send(proxy, None, [*history, user("Thanks.")])
    parent_turn = engine.requests[-1]["messages"]
    edited = [*history, user("Thanks, noted.")]
    engine.reply_json(completion("Noted.", "Ok."))

    branch = conversation_of(await send(proxy, None, edited))
    branch_turn = engine.requests[-1]["messages"]
    # The branch's next turn reads its own stored copies.
    engine.reply_json(completion("Bye.", "Done."))
    await send(proxy, None, [*edited, reply("Noted."), user("Bye.")])
    next_branch_turn = engine.requests[-1]["messages"]

    assert branch != parent
    assert parent_turn[: len(second_round)] == second_round
    assert branch_turn[:-1] == parent_turn[:-1]
    assert next_branch_turn[: len(parent_turn) - 1] == parent_turn[:-1]


async def test_lookup_rounds_are_left_out_of_the_fold_and_leave_the_view_with_their_message(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    for _ in range(5):
        worker.reply_json(fold_reply(SUMMARY))
    _, history, _ = await looked_up(proxy, engine, worker)
    await wait_for_background(proxy)
    # More turns, until compaction has folded the lookup reply away.
    for k in range(6, 11):
        history.append(question(k))
        engine.reply_json(completion(answer(k)["content"], "Hmm."))
        await send(proxy, None, history)
        history.append(answer(k))
        await wait_for_background(proxy)
        if any(LOOKED_UP_ANSWER in fold for fold in folds(worker)):
            break
    engine.reply_json(completion("Done.", "Ok."))
    await send(proxy, None, [*history, user("Anything else?")])

    [folding_the_lookup] = [fold for fold in folds(worker) if LOOKED_UP_ANSWER in fold]
    assert LOOKUP not in folding_the_lookup and RELAY_ANSWER not in folding_the_lookup
    assert not [m for m in engine.requests[-1]["messages"] if m.get("role") == "tool"]


async def test_deleting_a_conversation_leaves_none_of_its_lookup_rounds_behind(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    doomed, history, _ = await looked_up(proxy, engine, worker)
    await wait_for_background(proxy)

    assert (await proxy.delete(f"/admin/conversations/{doomed}")).status_code == 200

    # A new conversation under the same id, with the reply the hidden rounds came before.
    engine.reply_json(completion("Hello.", "Hi."))
    await send(proxy, doomed, [*history, user("Hi?")])
    engine.reply_json(completion("Hello again.", "Hi."))
    await send(proxy, doomed, [*history, user("Hi?"), reply("Hello."), user("Still there?")])
    assert not [m for m in engine.requests[-1]["messages"] if m.get("role") == "tool"]


def folds(worker: FakeLlamaServer) -> list[str]:
    """What the worker was asked to fold, each request as one string."""
    return [json.dumps(request["messages"]) for request in worker.requests]


async def test_with_the_lookup_tool_off_requests_are_as_with_retrieval_alone(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    requests = {}
    for name, config in (("on", LOOKUP_CONFIG), ("off", ALONE_CONFIG)):
        (tmp_path / name).mkdir()
        async with make_proxy(tmp_path / name, upstreams(engine, worker), config=config) as proxy:
            history = [*await compacted(proxy, engine, worker), ASK_RELAY]
            engine.reply_json(completion("Port 8443.", "Found it."))
            await send(proxy, None, history)
        requests[name] = engine.requests[-1]

    assert offered(requests["on"]) == [LOOKUP]
    assert "tools" not in requests["off"]
    assert requests["off"]["messages"] == requests["on"]["messages"]


async def test_the_admin_transcript_shows_a_reply_s_lookup_rounds_with_each_lookup_s_query_and_snippets(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    conversation, history, second_round = await looked_up(proxy, engine, worker)
    hidden = second_round[-2:]

    response = (await proxy.get(f"/admin/conversations/{conversation}/transcript")).json()

    assert [m["content"] for m in response["messages"]] == [m["content"] for m in history]
    [addition] = [a for a in response["additions"] if a["kind"] == "lookups"]
    assert addition["seq"] == len(history) - 1
    assert addition["rounds"] == hidden
    [found] = addition["lookups"]
    assert found["query"] == "relay port"
    assert found["result"] == hidden[1]["content"]
    assert RELAY_ANSWER in {response["messages"][s["source"]["seq"]]["content"] for s in found["snippets"]}
    assert all(s["scores"]["rank_by_words"] is not None for s in found["snippets"])


async def test_an_engine_error_in_a_later_round_reaches_the_harness_and_nothing_is_recorded(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    [conversation] = (await proxy.get("/admin/conversations")).json()["conversations"]
    engine.reply_json(calls(lookup("relay port")))
    engine.reply_json({"error": {"code": 500, "message": "fake: the engine fell over"}}, status=500)

    response = await send(proxy, None, history)

    assert response.status_code == 500
    assert LOOKUP not in response.text
    # The turn wasn't recorded, so the harness can send it again.
    assert len(await transcript(proxy, conversation["id"])) == conversation["message_count"]


async def test_a_call_past_the_limit_after_the_limit_message_is_dropped_and_the_reply_ends(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    for k in range(1, 6):
        engine.reply_json(calls(lookup(f"relay attempt {k}", f"call_lookup_{k}")))

    payload = (await send(proxy, None, history)).json()

    message = payload["choices"][0]["message"]
    assert "tool_calls" not in message
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert LOOKUP not in json.dumps(payload)


async def test_a_lookup_brings_back_nothing_already_in_view_from_this_turn(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_RELAY]
    engine.reply_json(calls(lookup("relay port", "call_lookup_1")))
    engine.reply_json(calls(lookup("relay port", "call_lookup_2")))
    engine.reply_json(answered("Port 8443."))

    await send(proxy, None, history)

    final = engine.requests[-1]["messages"]
    # Retrieval brought the relay answer back with the question; neither lookup repeats it.
    assert RELAY_ANSWER in final[-5]["content"]
    assert [m["role"] for m in final[-4:]] == ["assistant", "tool", "assistant", "tool"]
    assert RELAY_ANSWER not in final[-3]["content"] and RELAY_ANSWER not in final[-1]["content"]


def call_deltas(call_id: str, name: str, arguments: dict[str, Any], index: int = 0) -> list[dict[str, Any]]:
    """A tool call as the engine streams it: its name, then its arguments in two pieces."""
    text = json.dumps(arguments)
    return [
        engine_event({"tool_calls": [{"index": index, "id": call_id, "type": "function", "function": {"name": name, "arguments": ""}}]}),
        engine_event({"tool_calls": [{"index": index, "function": {"arguments": text[: len(text) // 2]}}]}),
        engine_event({"tool_calls": [{"index": index, "function": {"arguments": text[len(text) // 2:]}}]}),
    ]


# A streamed round that thinks, says a word, and looks the relay up.
LOOKUP_ROUND = [
    engine_event({"role": "assistant", "reasoning_content": "Let me look."}),
    engine_event({"content": "Checking. "}),
    *call_deltas("call_lookup_1", LOOKUP, {"query": "relay port"}),
    engine_event(finish="tool_calls", tokens=usage(100, 5)),
]
# A streamed round that answers, with a completion id of its own.
ANSWER_ROUND = [
    engine_event({"role": "assistant", "reasoning_content": "Now I know."}, completion_id="chatcmpl-r2"),
    engine_event({"content": "The relay "}, completion_id="chatcmpl-r2"),
    engine_event({"content": "listens on 8443."}, completion_id="chatcmpl-r2"),
    engine_event(finish="stop", completion_id="chatcmpl-r2", tokens=usage(120, 7)),
]
# The text a harness hears from the two rounds: each round's after the last's, a blank line apart.
HEARD = "Checking. \n\nThe relay listens on 8443."


async def test_a_streamed_request_is_offered_the_lookup_tool_too(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(ANSWER_ROUND)

    assert (await send(proxy, None, history, stream=True, tools=[READ_FILE])).status_code == 200

    assert offered(engine.requests[-1]) == ["read_file", LOOKUP]


async def test_a_streamed_reply_with_a_lookup_round_reaches_the_harness_as_one_stream(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(LOOKUP_ROUND)
    engine.reply_stream(ANSWER_ROUND)

    response = await send(proxy, None, history, stream=True)

    assert response.status_code == 200
    body = response.content
    events = events_of(body)
    assert parse_sse(body)[-1] == "[DONE]"
    assert LOOKUP not in body.decode() and "call_lookup_1" not in body.decode()
    assert {e["id"] for e in events} == {"chatcmpl-r1"}
    # Each round's thinking and text after the last's, kept apart by a blank line.
    assert said(events, "reasoning_content") == "Let me look.\n\nNow I know."
    assert said(events, "content") == HEARD
    finishes = [e["choices"][0]["finish_reason"] for e in events if e.get("choices") and e["choices"][0]["finish_reason"]]
    assert finishes == ["stop"]
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["usage"] == usage(100 + 120, 5 + 7)
    # The second round saw the hidden call and its result, as a non-streamed reply's would.
    call, result = engine.requests[-1]["messages"][-2:]
    assert [c["function"]["name"] for c in call["tool_calls"]] == [LOOKUP]
    assert RELAY_ANSWER in result["content"]


async def test_a_streamed_reply_s_lookup_rounds_come_back_on_the_next_request(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(LOOKUP_ROUND)
    engine.reply_stream(ANSWER_ROUND)
    conversation = conversation_of(await send(proxy, None, history, stream=True))
    second_round = engine.requests[-1]["messages"]
    engine.reply_json(completion("You're welcome.", "Polite."))

    # The harness heard both rounds' text, and echoes it as the reply.
    await send(proxy, None, [*history, reply(HEARD), user("Thanks.")])

    next_request = engine.requests[-1]["messages"]
    assert next_request[: len(second_round)] == second_round
    # The model sees the last round as it gave it; the transcript holds what the harness heard.
    assert next_request[len(second_round)] == {
        "role": "assistant", "content": "The relay listens on 8443.", "reasoning_content": "Now I know."
    }
    recorded = (await transcript(proxy, conversation))[len(history)]
    assert recorded["content"] == HEARD
    assert recorded["reasoning_content"] == "Let me look.\n\nNow I know."


# A streamed round that thinks, then ends without saying anything (an empty answer), and the
# answer retry that continues it after its thinking.
EMPTY_ROUND = [
    engine_event({"role": "assistant", "reasoning_content": "Now I know."}, completion_id="chatcmpl-r2"),
    engine_event(finish="stop", completion_id="chatcmpl-r2", tokens=usage(120, 3)),
]
RETRY_ROUND = [
    engine_event({"role": "assistant", "content": "The relay listens on 8443."}, completion_id="chatcmpl-r3"),
    engine_event(finish="stop", completion_id="chatcmpl-r3", tokens=usage(125, 7)),
]


async def test_an_empty_answer_after_a_lookup_round_is_retried_and_comes_back_as_the_retry_saw_it(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(LOOKUP_ROUND)
    engine.reply_stream(EMPTY_ROUND)
    engine.reply_stream(RETRY_ROUND)

    response = await send(proxy, None, history, stream=True)
    second_round, retry = (request["messages"] for request in engine.requests[-2:])
    engine.reply_json(completion("You're welcome.", "Polite."))
    await send(proxy, None, [*history, reply(HEARD), user("Thanks.")])

    events = events_of(response.content)
    assert said(events, "content") == HEARD
    assert events[-1]["usage"] == usage(100 + 120 + 125, 5 + 3 + 7)
    assert retry == [*second_round, {"role": "assistant", "content": "", "reasoning_content": "Now I know."}]
    next_request = engine.requests[-1]["messages"]
    assert next_request[: len(second_round)] == second_round
    assert next_request[len(second_round)] == {
        "role": "assistant", "content": "The relay listens on 8443.", "reasoning_content": "Now I know."
    }


async def test_an_answer_retry_that_calls_lookup_is_answered_with_its_thinking_counted_once(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    # An empty answer thinking four words (four tokens to the fake engine's tokenizer); its
    # retry repeats that thinking, as llama-server's whole reply does, and calls lookup.
    engine.reply_json(completion("", "Need maybe a tool.", "chatcmpl-empty"))
    engine.reply_json(calls(lookup("relay port"), thought="Need maybe a tool."))
    engine.reply_json(answered(LOOKED_UP_ANSWER))

    payload = (await send(proxy, None, history)).json()

    assert payload["choices"][0]["message"]["content"] == LOOKED_UP_ANSWER
    first, retry, after_lookup = engine.requests[-3:]
    hidden_call, result = after_lookup["messages"][len(first["messages"]):]
    assert hidden_call["reasoning_content"] == "Need maybe a tool."
    assert [c["function"]["name"] for c in hidden_call["tool_calls"]] == [LOOKUP]
    assert result["role"] == "tool"
    assert "continue_final_message" not in after_lookup
    assert retry["reasoning_budget_tokens"] == after_lookup["reasoning_budget_tokens"] == first["reasoning_budget_tokens"] - 4


async def test_every_round_of_a_reply_tells_the_model_the_same_thinking_level(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # Rendered into the system message, so a round telling it differently would reprocess the
    # whole prompt instead of extending the cached one.
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json(completion("", "Need maybe a tool.", "chatcmpl-empty"))
    engine.reply_json(calls(lookup("relay port"), thought="Need maybe a tool."))
    engine.reply_json(answered(LOOKED_UP_ANSWER))

    await send(proxy, None, history, reasoning_effort="low")

    rounds = engine.requests[-3:]  # the empty answer, its retry, and the round after its lookup
    assert [r["chat_template_kwargs"] for r in rounds] == [{"reasoning_effort": "low"}] * 3


async def test_a_streamed_reply_s_harness_tool_calls_arrive_whole_and_a_discarded_one_never_does(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(
        [
            *call_deltas("call_discarded", "read_file", {"path": "old.toml"}),
            *call_deltas("call_lookup_1", LOOKUP, {"query": "relay port"}, index=1),
            engine_event(finish="tool_calls", tokens=usage(100, 5)),
        ]
    )
    engine.reply_stream(
        [
            engine_event({"content": "Reading it."}, completion_id="chatcmpl-r2"),
            *call_deltas("call_kept", "read_file", {"path": "relay.toml"}),
            engine_event(finish="tool_calls", completion_id="chatcmpl-r2", tokens=usage(120, 7)),
        ]
    )

    body = (await send(proxy, None, history, stream=True, tools=[READ_FILE])).content

    assert "call_discarded" not in body.decode() and "old.toml" not in body.decode()
    events = events_of(body)
    with_calls = [e for e in events if e.get("choices") and e["choices"][0]["delta"].get("tool_calls")]
    [whole] = with_calls
    [call] = whole["choices"][0]["delta"]["tool_calls"]
    assert call["id"] == "call_kept"
    assert json.loads(call["function"]["arguments"]) == {"path": "relay.toml"}
    # Whole, after the message's text, and before the one finish.
    assert events.index(whole) > next(i for i, e in enumerate(events) if said([e], "content"))
    assert [e["choices"][0]["finish_reason"] for e in events if e["choices"][0]["finish_reason"]] == ["tool_calls"]


async def test_a_streamed_reply_without_lookups_tells_the_harness_what_one_not_offered_the_tool_does(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    replies = {}
    for name, config in (("v1", ALONE_CONFIG), ("lookups", LOOKUP_CONFIG)):
        (tmp_path / name).mkdir()
        async with make_proxy(tmp_path / name, upstreams(engine, worker), config=config) as proxy:
            history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
            engine.reply_stream(ANSWER_ROUND)
            replies[name] = events_of((await send(proxy, None, history, stream=True)).content)

    v1, relayed = replies["v1"], replies["lookups"]
    for field in ("content", "reasoning_content"):
        assert said(relayed, field) == said(v1, field)
    assert relayed[-1]["choices"][0]["finish_reason"] == v1[-1]["choices"][0]["finish_reason"] == "stop"
    assert relayed[-1]["usage"] == v1[-1]["usage"] == usage(120, 7)


async def test_a_streamed_reply_s_text_reaches_the_harness_before_the_model_s_message_ends(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    async with make_app(tmp_path, upstreams(engine, worker), config=LOOKUP_CONFIG) as app:
        client = client_for(app)
        history = [*await compacted(client, engine, worker), ASK_AGAIN]
        # The engine holds after the thinking and the first words, before the lookup call.
        held = engine.reply_held_stream(LOOKUP_ROUND, held_after=2)
        engine.reply_stream(ANSWER_ROUND)
        harness = LeavingHarness(app, "/v1/chat/completions", streamed_request(history))
        request = asyncio.create_task(harness.send_request())
        await asyncio.wait_for(held.holding.wait(), timeout=5)
        await asyncio.sleep(0.05)

        relayed_so_far = b"".join(m.get("body", b"") for m in harness.sent if m["type"] == "http.response.body")
        held.release.set()
        await asyncio.wait_for(request, timeout=5)

    assert "Let me look." in relayed_so_far.decode() and "Checking. " in relayed_so_far.decode()


async def test_a_harness_leaving_in_a_lookup_round_frees_the_slot_and_nothing_is_recorded(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    async with make_app(tmp_path, upstreams(engine, worker), config=LOOKUP_CONFIG) as app:
        client = client_for(app)
        history = [*await compacted(client, engine, worker), ASK_AGAIN]
        [conversation] = (await client.get("/admin/conversations")).json()["conversations"]
        engine.reply_stream(LOOKUP_ROUND)
        # The second round holds in the middle of its answer.
        held = engine.reply_held_stream(ANSWER_ROUND, held_after=2)
        harness = LeavingHarness(app, "/v1/chat/completions", streamed_request(history))
        request = asyncio.create_task(harness.send_request())
        await asyncio.wait_for(held.holding.wait(), timeout=5)

        harness.leave()
        await asyncio.wait_for(request, timeout=5)
        held.release.set()

        # The slot is free: another request gets an answer at once.
        engine.reply_json(completion("Hello.", ""))
        other = await asyncio.wait_for(send(client, None, [user("Say hello.")], model="qwen3.8-passthrough"), 5)
        assert other.status_code == 200
        assert len(await transcript(client, conversation["id"])) == conversation["message_count"]


def streamed_request(history: list[dict[str, Any]]) -> dict[str, Any]:
    return {"model": "qwen3.8-managed", "messages": history, "stream": True}


async def test_a_streamed_reply_whose_later_round_cant_reach_the_engine_ends_with_an_error_event(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    [conversation] = (await proxy.get("/admin/conversations")).json()["conversations"]
    engine.reply_stream(LOOKUP_ROUND)
    engine.fail_connection()

    response = await send(proxy, None, history, stream=True)

    assert response.status_code == 200
    events = parse_sse(response.content)
    assert "[DONE]" not in events
    last = events[-1]
    assert isinstance(last, dict) and "unavailable" in last["error"]["message"]
    assert len(await transcript(proxy, conversation["id"])) == conversation["message_count"]


async def test_a_later_round_gets_only_the_reasoning_budget_the_earlier_rounds_left(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    # Round one thinks three words: three tokens to the fake engine's tokenizer.
    engine.reply_json(calls(lookup("relay port"), thought="Let me look."))
    engine.reply_json(answered(LOOKED_UP_ANSWER))

    await send(proxy, None, history)

    first, second = engine.requests[-2:]
    assert second["reasoning_budget_tokens"] == first["reasoning_budget_tokens"] - 3


async def test_a_later_streamed_round_may_think_what_is_left_of_the_budget_and_the_line_end_wait(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(LOOKUP_ROUND)  # thinks three words: three tokens to the fake engine
    engine.reply_stream(ANSWER_ROUND)

    await send(proxy, None, history, stream=True)

    first, second = engine.requests[-2:]
    assert first["reasoning_budget_tokens"] == 4096 + 200
    assert second["reasoning_budget_tokens"] == 4096 + 200 - 3


async def test_past_the_budget_a_lookup_round_s_thinking_ends_at_its_first_line_end(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # A low level of ten tokens, eight of them thought before the lookup.
    config = LOOKUP_CONFIG + "\n[thinking.levels]\nlow = 10\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
        engine.reply_stream([
            *(engine_event({"reasoning_content": f"a{k} "}) for k in range(1, 9)),
            *call_deltas("call_lookup_1", LOOKUP, {"query": "relay port"}),
            engine_event(finish="tool_calls", tokens=usage(100, 8)),
        ])
        engine.reply_stream([
            *(engine_event({"reasoning_content": piece}, completion_id="chatcmpl-r2") for piece in ["b1 ", "b2 ", "b3\n", "b4\n"]),
            *ANSWER_ROUND[1:],
        ])

        await send(proxy, None, history, stream=True, reasoning_effort="low")

    # The budget is spent at the lookup round's third token; the line ends there.
    assert engine.control_calls == [{"id": "chatcmpl-r2", "action": "reasoning_end"}]


async def test_a_round_that_starts_past_the_budget_gets_no_wait_for_a_line_end(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    # The first round thinks twelve tokens of a ten-token budget, ending its thinking at a line end.
    config = LOOKUP_CONFIG + "\n[thinking.levels]\nlow = 10\n"
    async with make_proxy(tmp_path, upstreams(engine, worker), config=config) as proxy:
        history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
        engine.reply_stream([
            *(engine_event({"reasoning_content": f"a{k}{chr(10) if k == 12 else ' '}"}) for k in range(1, 13)),
            *call_deltas("call_lookup_1", LOOKUP, {"query": "relay port"}),
            engine_event(finish="tool_calls", tokens=usage(100, 12)),
        ])
        engine.reply_stream(ANSWER_ROUND)

        await send(proxy, None, history, stream=True, reasoning_effort="low")

    # The overshoot is spent like the rest: the next round may think a token, as without the wait.
    assert engine.requests[-1]["reasoning_budget_tokens"] == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_a_later_round_asks_only_for_what_the_output_cap_has_left(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, stream: bool
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    if stream:
        engine.reply_stream([*LOOKUP_ROUND[:-1], engine_event(finish="tool_calls", tokens=usage(100, 600))])
        engine.reply_stream(ANSWER_ROUND)
    else:
        engine.reply_json({**calls(lookup("relay port")), "usage": usage(100, 600)})
        engine.reply_json(answered(LOOKED_UP_ANSWER))

    await send(proxy, None, history, max_tokens=1000, stream=stream)

    first, second = engine.requests[-2:]
    assert first["max_tokens"] == 1000
    assert second["max_tokens"] == 400
    assert second["reasoning_budget_tokens"] <= 400


@pytest.mark.parametrize("stream", [False, True])
async def test_a_lookup_round_that_uses_up_the_output_cap_ends_the_reply_on_it(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, stream: bool
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    requests_before = len(engine.requests)
    if stream:
        engine.reply_stream([*LOOKUP_ROUND[:-1], engine_event(finish="tool_calls", tokens=usage(100, 1000))])
    else:
        engine.reply_json({**calls(lookup("relay port")), "usage": usage(100, 1000)})

    response = await send(proxy, None, history, max_tokens=1000, stream=stream)

    # No second round: nothing is left for it.
    assert len(engine.requests) == requests_before + 1
    assert LOOKUP not in response.text
    if stream:
        events = events_of(response.content)
        assert [e["choices"][0]["finish_reason"] for e in events if e["choices"][0]["finish_reason"]] == ["length"]
    else:
        assert response.json()["choices"][0]["finish_reason"] == "length"


async def test_reasoning_that_loops_across_a_round_boundary_is_ended_in_the_round_it_loops_in(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    # Each round on its own repeats too little to look like a loop; the two together do.
    half = LOOPING[:6]
    engine.reply_stream(
        [
            *(engine_event({"reasoning_content": piece}) for piece in half),
            *call_deltas("call_lookup_1", LOOKUP, {"query": "relay port"}),
            engine_event(finish="tool_calls", tokens=usage(100, 5)),
        ]
    )
    engine.reply_stream(
        [
            *(engine_event({"reasoning_content": piece}, completion_id="chatcmpl-r2") for piece in half),
            engine_event({"content": "Port 8443."}, completion_id="chatcmpl-r2"),
            engine_event(finish="stop", completion_id="chatcmpl-r2", tokens=usage(120, 7)),
        ]
    )

    assert (await send(proxy, None, history, stream=True)).status_code == 200

    assert engine.control_calls == [{"id": "chatcmpl-r2", "action": "reasoning_end"}]


async def test_the_output_cap_warning_describes_the_whole_reply(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_json({**calls(lookup("relay port"), thought="Let me look."), "usage": usage(100, 300)})
    ended = answered("The relay", tokens=700)
    ended["choices"][0]["finish_reason"] = "length"
    engine.reply_json(ended)
    caplog.set_level(logging.INFO, logger="localllmax.usage")

    await send(proxy, None, history, max_tokens=1000)

    [counts] = [r.getMessage() for r in caplog.records if "prompt_tokens=" in r.getMessage()]
    assert "completion_tokens=1000" in counts and "max_tokens=1000" in counts
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    # "Let me look." and "Now I know.": both rounds' thinking, six tokens.
    assert "thinking_tokens=6" in warning


async def test_a_streamed_reply_without_usage_logs_the_whole_reply_s_counts_from_its_timings(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer, caplog: pytest.LogCaptureFixture
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    # The harness asked for no usage: each round's counts come only in the engine's timings.
    timed = [{**event, "timings": {"cache_n": 90, "prompt_n": 10, "predicted_n": n}} for event, n in ((LOOKUP_ROUND[-1], 5), (ANSWER_ROUND[-1], 7))]
    for round_events, last in ((LOOKUP_ROUND, timed[0]), (ANSWER_ROUND, timed[1])):
        engine.reply_stream([*round_events[:-1], {k: v for k, v in last.items() if k != "usage"}])
    caplog.set_level(logging.INFO, logger="localllmax.usage")

    body = (await send(proxy, None, history, stream=True)).content

    assert events_of(body)[-1]["timings"] == {"cache_n": 180, "prompt_n": 20, "predicted_n": 12}
    [counts] = [r.getMessage() for r in caplog.records if "prompt_tokens=" in r.getMessage()]
    assert "completion_tokens=12" in counts


async def test_a_loop_in_a_later_round_is_ended_too(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(
        [
            *(engine_event({"reasoning_content": piece}) for piece in LOOPING),
            *call_deltas("call_lookup_1", LOOKUP, {"query": "relay port"}),
            engine_event(finish="tool_calls", tokens=usage(100, 5)),
        ]
    )
    engine.reply_stream(
        [
            *(engine_event({"reasoning_content": piece}, completion_id="chatcmpl-r2") for piece in LOOPING),
            engine_event({"content": "Port 8443."}, completion_id="chatcmpl-r2"),
            engine_event(finish="stop", completion_id="chatcmpl-r2", tokens=usage(120, 7)),
        ]
    )

    assert (await send(proxy, None, history, stream=True)).status_code == 200

    assert engine.control_calls == [
        {"id": "chatcmpl-r1", "action": "reasoning_end"},
        {"id": "chatcmpl-r2", "action": "reasoning_end"},
    ]
