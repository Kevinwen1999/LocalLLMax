"""The hardware evals' own setup, checked without a GPU: a mistake here costs a run of hours."""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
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
from localllmax.lookup import ANSWER_RETRY_LOG
from tests.samples import budget_line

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
    and transcripts whose question and reply carry snippets and lookups. Every reply streams
    `answer` (a delta) and ends with `finish`."""

    def __init__(self, answer: dict[str, str] | None = None, finish: str = "stop") -> None:
        self.chats: list[tuple[str | None, dict[str, object]]] = []
        self.answer = answer or {"content": "Level 3."}
        self.finish = finish

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            self.chats.append((request.headers.get("X-Conversation-Id"), body))
            events = [
                {"id": "c", "choices": [{"index": 0, "delta": self.answer, "finish_reason": None}]},
                {"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": self.finish}]},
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
        "| Profile | Planted facts | LongMemEval | Empty answers | Snippets per answer | Lookups per answer "
        "| TTFT median, planted turns (s) | TTFT median, LongMemEval questions (s) |"
    ) in report
    # No planted turns ran under it: no planted TTFT, and the questions' TTFT instead.
    assert "| qwen3.8-managed | - | 1/2 (50%) | 0/2 | 3.0 | 0.5 | - | 1.50 |" in report
    assert "| qwen3.8-managed | longmemeval | q1 | multi-session | yes | 4 | 1 |" in report
    assert "| qwen3.8-managed | longmemeval | q2 | multi-session | no | 2 | 0 |" in report


def test_the_recall_report_counts_each_profile_s_empty_answers() -> None:
    # The model thinks its way to the answer, then ends its turn without writing it.
    empty = fake_evaluation(FakeProxy(answer={"reasoning_content": "It's level 3. Final."}))
    empty.longmemeval("qwen3.8-managed", LME_ITEM)
    answered = fake_evaluation(FakeProxy())
    answered.longmemeval("qwen3.8-fast", LME_ITEM)
    empty.answers += answered.answers

    report = render(Settings(Path("x.toml"), 2500, "low", None, 1), empty, proxy_log="")

    assert "| Profile | Planted facts | LongMemEval | Empty answers | Snippets per answer |" in report
    assert "| qwen3.8-managed | - | - | 1/1, 1 left empty | 2.0 |" in report
    assert "| qwen3.8-fast | - | - | 0/1 | 2.0 |" in report


def test_an_empty_answer_the_answer_retry_rescued_still_counts_as_one() -> None:
    # The harness got the retry's answer; the proxy log says the reply was an empty answer first.
    evaluation = fake_evaluation(FakeProxy())
    evaluation.longmemeval("qwen3.8-managed", LME_ITEM)
    proxy_log = f"INFO localllmax.lookup {ANSWER_RETRY_LOG} c of conversation lme-1: continuing it after its thinking"

    report = render(Settings(Path("x.toml"), 2500, "low", None, 1), evaluation, proxy_log=proxy_log)

    assert "| qwen3.8-managed | - | - | 1/1, 0 left empty | 2.0 |" in report


def test_an_answer_cut_off_at_the_output_cap_while_thinking_is_not_an_empty_answer() -> None:
    evaluation = fake_evaluation(FakeProxy(answer={"reasoning_content": "Level 3, or was it"}, finish="length"))
    evaluation.longmemeval("qwen3.8-managed", LME_ITEM)

    report = render(Settings(Path("x.toml"), 2500, "low", None, 1), evaluation, proxy_log="")

    assert "| qwen3.8-managed | - | - | 0/1 | 2.0 |" in report


def test_the_recall_report_gives_each_answer_s_time_to_first_token() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    evaluation.answers = [
        Answer("qwen3.8-managed", "longmemeval", "q1", "multi-session", "Q?", "A", Reply(content="A", ttft_s=17.3),
               judge_prompt="", correct=True, added=AdditionCounts(4, 0)),
        Answer("qwen3.8-passthrough", "planted", "coding", "name", "Q?", "A", Reply(content="A"),
               judge_prompt="", correct=True),
    ]

    report = render(Settings(Path("x.toml"), 2500, "low", None, 1), evaluation, proxy_log="")

    assert "| Profile | Suite | Source | Kind | Right | Snippets | Lookups | TTFT (s) |" in report
    assert "| qwen3.8-managed | longmemeval | q1 | multi-session | yes | 4 | 0 | 17.30 |" in report
    # A reply with no time to first token recorded.
    assert "| qwen3.8-passthrough | planted | coding | name | yes | - | - | - |" in report


def test_the_recall_report_gives_each_answer_s_cached_and_processed_prompt_tokens() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    evaluation.answers = [
        Answer("qwen3.8-managed", "longmemeval", "q1", "multi-session", "Q?", "A",
               Reply(content="A", ttft_s=4.0, timings={"cache_n": 21000, "prompt_n": 1800}),
               judge_prompt="", correct=True, added=AdditionCounts(4, 0)),
        Answer("qwen3.8-managed", "longmemeval", "q2", "multi-session", "Q?", "A",
               Reply(content="A", ttft_s=9.0, timings={"cache_n": 0, "prompt_n": 23000}),
               judge_prompt="", correct=True, added=AdditionCounts(4, 0)),
    ]

    report = render(Settings(Path("x.toml"), 2500, "low", None, 2), evaluation, proxy_log="")

    assert "| TTFT (s) | Cached tokens | Processed tokens |" in report
    assert "| q1 | multi-session | yes | 4 | 0 | 4.00 | 21000 | 1800 |" in report
    # Beside the LongMemEval questions' median TTFT, the median of the prompt tokens they processed.
    assert "| TTFT median, LongMemEval questions (s) | Processed tokens median, LongMemEval questions |" in report
    assert "| - | 6.50 | 12400 |" in report


def test_the_recall_report_states_when_the_run_started_and_ended_and_how_long_it_took() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    settings = Settings(Path("x.toml"), 2500, "low", None, 0,
                        started=datetime(2026, 12, 4, 9, 5), ended=datetime(2026, 12, 4, 17, 17))

    report = render(settings, evaluation, proxy_log="")

    assert "Run: started 2026-12-04 09:05, ended 2026-12-04 17:17, took 8h 12m." in report


def test_the_recall_report_counts_each_profile_s_budget_cuts_and_those_at_a_line_end() -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, "run", DEFAULT_TURN_EFFORT, None)
    # Two planted turns and one answer: a turn cut at a line end, the answer cut by the engine.
    evaluation.turns["qwen3.8-managed"].append([Reply(completion_id="t1"), Reply(completion_id="t2")])
    evaluation.answers = [
        Answer("qwen3.8-managed", "planted", "coding", "number", "Q?", "A", Reply(completion_id="a1", content="A"),
               judge_prompt="", correct=True),
    ]
    proxy_log = "\n".join([budget_line("t2", "line_end"), budget_line("a1", "engine"), budget_line("other", "engine")])

    report = render(Settings(Path("x.toml"), 2500, "low", None, 0), evaluation, proxy_log=proxy_log)

    assert "| Loops ended | Budget cuts |" in report
    assert "| 0/2 | 2/3, 1 at a line end |" in report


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
