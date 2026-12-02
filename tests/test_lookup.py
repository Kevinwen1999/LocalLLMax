"""The lookup tool (ADR 0007): from a managed conversation's first compaction on, the proxy
offers the model a tool to search the out-of-view transcript, answers its calls itself within
the reply, and keeps them from the harness."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.compacting import SUMMARY, answer, fold_reply, question, wait_for_background
from tests.conftest import make_proxy, upstreams
from tests.conversations import completion, conversation_of, reply, send, transcript, user
from tests.fakes import FakeLlamaServer
from tests.retrieving import ALONE_CONFIG, ASK_RELAY, LOOKUP_CONFIG, RELAY_ANSWER, compacted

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


def usage(prompt: int, completion_tokens: int) -> dict[str, int]:
    return {"prompt_tokens": prompt, "completion_tokens": completion_tokens, "total_tokens": prompt + completion_tokens}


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


async def test_a_streamed_request_is_not_offered_the_lookup_tool_which_only_non_streamed_replies_answer(
    proxy: httpx.AsyncClient, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> None:
    history = [*await compacted(proxy, engine, worker), ASK_AGAIN]
    engine.reply_stream(
        [
            {"id": "chatcmpl-9", "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"content": "Port 8443."}, "finish_reason": None}]},
            {"id": "chatcmpl-9", "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
    )

    assert (await send(proxy, None, history, stream=True, tools=[READ_FILE])).status_code == 200

    assert offered(engine.requests[-1]) == ["read_file"]
