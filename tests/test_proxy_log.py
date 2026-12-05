"""The evals read the proxy log by the words of its lines: what each eval reads from what the
proxy logs, for a request through the proxy and the fake engine (tests/proxy_logs.py)."""

from __future__ import annotations

from evals.recall import budget_cuts, empty_answers_cell, loops_ended
from evals.recall_results import Answer
from evals.runtime import Reply, TurnResult, attach_interventions
from tests.proxy_logs import logged_answer_retry, logged_budget_cut, logged_loop_end


async def test_the_evals_read_where_the_reasoning_budget_cut_each_reply_from_the_proxy_log() -> None:
    log = await logged_budget_cut("chatcmpl-a", "line_end") + await logged_budget_cut("chatcmpl-b", "engine")

    assert budget_cuts(log) == {"chatcmpl-a": "line_end", "chatcmpl-b": "engine"}


async def test_the_evals_read_which_replies_thinking_the_thinking_governor_ended_as_a_loop_from_the_proxy_log(
) -> None:
    log = await logged_loop_end("chatcmpl-loop") + await logged_budget_cut("chatcmpl-cut", "engine")
    replies = [Reply(completion_id=c) for c in ("chatcmpl-loop", "chatcmpl-cut", "chatcmpl-none")]

    assert loops_ended(replies, log) == 1


async def test_the_evals_read_which_answers_were_empty_answers_the_answer_retry_rescued_from_the_proxy_log() -> None:
    log = await logged_answer_retry("chatcmpl-empty")
    # The harness got the retry's answer, so only the proxy log tells the first answer was empty.
    answers = [
        Answer("qwen3.8-managed", "longmemeval", "q", "kind", "Q?", "A",
               Reply(completion_id=c, content="SQLite.", finish_reason="stop"), judge_prompt="")
        for c in ("chatcmpl-empty", "chatcmpl-other")
    ]

    assert empty_answers_cell(answers, log) == "1/2, 0 left empty"


async def test_the_runtime_eval_reads_each_turn_s_thinking_governor_interventions_from_the_proxy_log() -> None:
    log = await logged_loop_end("chatcmpl-loop") + await logged_budget_cut("chatcmpl-cut", "line_end")
    turns = [TurnResult("qwen3.8-passthrough", "chat", n, Reply(completion_id=c), new_message_tokens=10)
             for n, c in enumerate(("chatcmpl-loop", "chatcmpl-cut", "chatcmpl-none"), start=1)]

    attach_interventions(turns, log)

    assert [turn.interventions for turn in turns] == [["loop ended"], ["budget reached"], []]
