"""The hardware evals' own setup, checked without a GPU: a mistake here costs a run of hours."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import httpx
import pytest

from evals.planted import CHARS_PER_TOKEN, PLANTED, Filler, PlantedConversation, Turn
from evals.recall import (
    DEFAULT_FILLER_TOKENS,
    DEFAULT_TURN_EFFORT,
    AdditionCounts,
    Answer,
    Evaluation,
    Proxy,
    Settings,
    render,
)
from evals.runtime import Reply, utf8_console
from localllmax.config import load_config

CONFIG = load_config(Path("localllmax.toml"))
# The answer part of one reply, generously; the chat template drops earlier turns' thinking.
REPLY_TOKENS = 600
# Slack on the characters-per-token ratios, which were measured on the main model's tokenizer.
RATIO_SLACK = 1.1


def prose_tokens(text: str) -> float:
    return len(text) / CHARS_PER_TOKEN["notes"] * RATIO_SLACK


def turn_tokens(conversation: PlantedConversation, turn: Turn | Filler) -> float:
    if isinstance(turn, Filler):
        return DEFAULT_FILLER_TOKENS * RATIO_SLACK + prose_tokens(conversation.filler_request)
    return prose_tokens(turn.text)


@pytest.mark.parametrize("conversation", PLANTED, ids=lambda c: c.name)
def test_a_planted_conversation_fits_the_main_model_context_without_compaction(
    conversation: PlantedConversation,
) -> None:
    # The passthrough profile is the baseline: it must hold every turn and the question.
    main = CONFIG.upstreams["main"].launch
    assert main is not None
    longest_question = max((fact.question for fact in conversation.facts), key=len)
    tokens = (
        prose_tokens(conversation.system)
        + sum(turn_tokens(conversation, turn) + REPLY_TOKENS for turn in conversation.turns)
        + prose_tokens(longest_question)
        + REPLY_TOKENS
    )
    assert tokens < main.ctx_size


@pytest.mark.parametrize("conversation", PLANTED, ids=lambda c: c.name)
def test_the_first_facts_are_followed_by_enough_text_to_be_compacted(conversation: PlantedConversation) -> None:
    first_filler = next(i for i, turn in enumerate(conversation.turns) if isinstance(turn, Filler))
    # Counting the pastes alone, without slack or replies: a lower bound.
    after = sum(DEFAULT_FILLER_TOKENS for turn in conversation.turns[first_filler:] if isinstance(turn, Filler))
    assert after > CONFIG.managed.compaction_trigger_tokens


def test_scripted_turns_think_at_the_low_level_and_questions_at_the_profile_default() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    # A medium budget (4,096 tokens) was used up on every filler turn of the first full run.
    assert evaluation.turn_thinking("qwen3.8-managed") == {"reasoning_effort": "low"}
    assert evaluation.turn_thinking("qwen3.8-fast") == {}
    assert evaluation.question_thinking() == {}


def test_the_recall_report_lists_recall_per_profile_and_each_miss() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    def answer(question: str, expected: str, reply: str, correct: bool) -> Answer:
        return Answer("qwen3.8-managed", "planted", "coding", "number", question, expected, Reply(content=reply),
                      judge_prompt="", compactions=3, correct=correct)

    evaluation.answers = [
        answer("How many attempts?", "7", "7", True),
        answer("Which port?", "8443", "Port 80 ⚠", False),
    ]
    report = render(Settings(Path("x.toml"), 2500, "low", None, 0), evaluation, proxy_log="")
    assert "| qwen3.8-managed | 1/2 (50%) |" in report
    assert "- **Question:** Which port?" in report
    assert "- **Answer given:** Port 80 ⚠" in report


def test_the_eval_console_prints_characters_a_windows_code_page_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    utf8_console()
    print("garbage check ⚠ → done")
    console.flush()
    assert console.buffer.getvalue().decode("utf-8").strip() == "garbage check ⚠ → done"


# One LongMemEval question: one short session, then the question.
LME_ITEM = {
    "question_id": "q1",
    "question_type": "single-session-user",
    "question": "Where did I park?",
    "question_date": "2023/05/30",
    "answer": "Level 3",
    "haystack_sessions": [[{"role": "user", "content": "I parked on level 3."}, {"role": "assistant", "content": "Noted."}]],
    "haystack_dates": ["2023/05/20"],
}


class FakeProxy:
    """The proxy's HTTP API as the eval uses it: streamed chats, background waits, snapshots,
    and transcripts whose question and reply carry snippets and lookups."""

    def __init__(self) -> None:
        self.chats: list[tuple[str | None, dict[str, object]]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            self.chats.append((request.headers.get("X-Conversation-Id"), body))
            events = [
                {"id": "c", "choices": [{"index": 0, "delta": {"content": "Level 3."}, "finish_reason": None}]},
                {"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
            sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            conversation = request.headers.get("X-Conversation-Id") or "c-branch"
            return httpx.Response(200, text=sse, headers={"X-Conversation-Id": conversation})
        if path == "/admin/background/wait":
            return httpx.Response(200, json={})
        if path.endswith("/snapshots"):
            return httpx.Response(200, json={"snapshots": [{"compacted_through": 2}]})
        if path.endswith("/transcript"):
            # The last chat was the question: the last of its messages, at that position in the
            # transcript (which counts the system message, as the chat's messages do).
            asked = len(self.chats[-1][1]["messages"]) - 1  # type: ignore[arg-type]
            return httpx.Response(200, json={"messages": [], "additions": [
                {"seq": asked, "kind": "retrieved_snippets", "query": "", "text": "",
                 "snippets": [{"text": "a"}, {"text": "b"}]},
                {"seq": asked + 1, "kind": "lookups", "rounds": [], "lookups": [{"query": "x"}], "seen": None},
            ]})
        return httpx.Response(404)


def fake_evaluation(fake: FakeProxy) -> Evaluation:
    proxy = Proxy(httpx.Client(transport=httpx.MockTransport(fake.handle)), "http://proxy.test")
    return Evaluation(proxy, CONFIG, "run", DEFAULT_TURN_EFFORT, None)


def test_longmemeval_runs_each_profile_in_a_conversation_of_its_own() -> None:
    fake = FakeProxy()
    evaluation = fake_evaluation(fake)

    for profile in ("qwen3.8-managed", "qwen3.8-fast"):
        evaluation.longmemeval(profile, LME_ITEM)

    conversations = {(conversation, body["model"]) for conversation, body in fake.chats}
    assert {model for _, model in conversations} == {"qwen3.8-managed", "qwen3.8-fast"}
    assert len({conversation for conversation, _ in conversations}) == 2
    assert [a.profile for a in evaluation.answers] == ["qwen3.8-managed", "qwen3.8-fast"]


def test_an_answer_records_the_snippets_on_its_question_and_the_lookups_in_its_reply() -> None:
    evaluation = fake_evaluation(FakeProxy())

    evaluation.longmemeval("qwen3.8-managed", LME_ITEM)

    [answer] = evaluation.answers
    assert answer.added == AdditionCounts(snippets=2, lookups=1)


def test_the_recall_report_gives_each_answer_s_snippets_and_lookups_and_their_mean_per_profile() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    evaluation.answers = [
        Answer("qwen3.8-managed", "longmemeval", "q1", "multi-session", "Q?", "A", Reply(content="A", ttft_s=1.0),
               judge_prompt="", compactions=8, correct=True, added=AdditionCounts(4, 1)),
        Answer("qwen3.8-managed", "longmemeval", "q2", "multi-session", "Q?", "A", Reply(content="B", ttft_s=2.0),
               judge_prompt="", compactions=8, correct=False, added=AdditionCounts(2, 0)),
    ]

    report = render(Settings(Path("x.toml"), 2500, "low", None, 2, commit="abc1234"), evaluation, proxy_log="")

    assert (
        "| Profile | Planted facts | LongMemEval | Snippets per answer | Lookups per answer "
        "| TTFT median, planted turns (s) | TTFT median, LongMemEval questions (s) |"
    ) in report
    # No planted turns ran under it: no planted TTFT, and the questions' TTFT instead.
    assert "| qwen3.8-managed | - | 1/2 (50%) | 3.0 | 0.5 | - | 1.50 |" in report
    assert "| qwen3.8-managed | longmemeval | q1 | multi-session | yes | 4 | 1 |" in report
    assert "| qwen3.8-managed | longmemeval | q2 | multi-session | no | 2 | 0 |" in report


def test_the_recall_report_records_the_commit_the_profiles_switches_and_the_retrieval_settings() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    evaluation.answers = [
        Answer(profile, "planted", "coding", "number", "Q?", "A", Reply(content="A"), judge_prompt="")
        for profile in ("qwen3.8-managed", "qwen3.8-passthrough")
    ]

    report = render(Settings(Path("x.toml"), 2500, "low", None, 2, commit="abc1234"), evaluation, proxy_log="")

    assert "Commit: `abc1234`." in report
    assert "`qwen3.8-managed`: retrieval on, lookup tool on" in report
    assert "`qwen3.8-passthrough`: passthrough" in report
    managed = CONFIG.managed
    assert (
        f"relevance floor {managed.retrieval_relevance_floor}, allowance {managed.retrieval_allowance_tokens} "
        f"tokens, clip window {managed.snippet_clip_chars} characters"
    ) in report
