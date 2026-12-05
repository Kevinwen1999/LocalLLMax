"""The hardware evals' own setup, checked without a GPU: a mistake here costs a run of hours."""

from __future__ import annotations

import io
import itertools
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
    Evaluation,
    Proxy,
    Settings,
    render,
)
from evals.recall_results import AdditionCounts, Answer, ResultsFile, RunPart, RunResults
from evals.runtime import LogTail, Reply, utf8_console
from localllmax.config import load_config
from tests.proxy_logs import logged_answer_retry, logged_budget_cut

CONFIG = load_config(Path("localllmax.toml"))
# The answer part of one reply, generously; the chat template drops earlier turns' thinking.
REPLY_TOKENS = 600
# Slack on the characters-per-token ratios, which were measured on the main model's tokenizer.
RATIO_SLACK = 1.1
SETTINGS = Settings(Path("x.toml"), 2500, "low", None, 2)
OPTIONS = {"profiles": "qwen3.8-managed"}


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


@pytest.fixture
def results_file(tmp_path: Path) -> ResultsFile:
    return ResultsFile.start(tmp_path / "results.jsonl", "run", "abc1234", OPTIONS)


def test_scripted_turns_think_at_the_low_level_and_questions_at_the_profile_default(results_file: ResultsFile) -> None:
    evaluation = Evaluation(Proxy(httpx.Client(), ""), CONFIG, results_file, DEFAULT_TURN_EFFORT, None)
    # A medium budget (4,096 tokens) was used up on every filler turn of the first full run.
    assert evaluation.turn_thinking("qwen3.8-managed") == {"reasoning_effort": "low"}
    assert evaluation.turn_thinking("qwen3.8-fast") == {}
    assert evaluation.question_thinking() == {}


def test_the_recall_report_lists_recall_per_profile_and_each_miss() -> None:
    def answer(question: str, expected: str, reply: str, correct: bool) -> Answer:
        return Answer("qwen3.8-managed", "planted", "coding", "number", question, expected, Reply(content=reply),
                      judge_prompt="", compactions=3, correct=correct)

    results = RunResults(answers=[
        answer("How many attempts?", "7", "7", True),
        answer("Which port?", "8443", "Port 80 ⚠", False),
    ])
    report = render(SETTINGS, CONFIG, results)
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
# Two sessions too long to be fed in together: its history goes in two pieces.
LME_ITEM_2 = {
    **LME_ITEM, "question_id": "q2", "question": "What did I have for lunch?", "answer": "Soup",
    "haystack_sessions": [[{"role": "user", "content": "I had soup. " + "Filler. " * 3000}]] * 2,
    "haystack_dates": ["2023/05/21", "2023/05/22"],
}

# Completion ids no two fake replies share, across fakes too.
COMPLETION_IDS = (f"chatcmpl-{n}" for n in itertools.count())
# The completion id of the proxy log a FakeProxy writes for each reply, under that reply's id.
LOGGED_COMPLETION = "chatcmpl-logged"


class Killed(BaseException):
    """What stops a run in the fake, as a shutdown would: nothing in the eval catches it."""


class FakeProxy:
    """The proxy's HTTP API as the eval uses it: streamed chats, background waits, snapshots,
    and transcripts whose question and reply carry snippets and lookups. Every reply streams
    `answer` (a delta) and ends with `finish`. With `log`, it writes `reply_log` there for every
    reply: the proxy's log of a reply whose completion id was LOGGED_COMPLETION, under that
    reply's id. With `killed_at`, the chat of that number (from 1) never returns, and the results
    file is kept as it stood then (see `shut_down`)."""

    def __init__(
        self, answer: dict[str, str] | None = None, finish: str = "stop", log: Path | None = None,
        reply_log: str = "", killed_at: int | None = None, results: Path | None = None,
    ) -> None:
        self.chats: list[tuple[str | None, dict[str, object]]] = []
        self.answer = answer or {"content": "Level 3."}
        self.finish = finish
        self.log = log
        self.reply_log = reply_log
        self.killed_at = killed_at
        self.results = results
        self.results_at_kill = b""

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            self.chats.append((request.headers.get("X-Conversation-Id"), body))
            if len(self.chats) == self.killed_at:
                if self.results:
                    self.results_at_kill = self.results.read_bytes()
                raise Killed
            completion = next(COMPLETION_IDS)
            if self.log:
                with self.log.open("a", encoding="utf-8") as f:
                    f.write(self.reply_log.replace(LOGGED_COMPLETION, completion))
            events = [
                {"id": completion, "choices": [{"index": 0, "delta": self.answer, "finish_reason": None}]},
                {"id": completion, "choices": [{"index": 0, "delta": {}, "finish_reason": self.finish}]},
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

    def asked(self) -> list[str]:
        """The last message of every chat: the question, on a chat that asked one."""
        return [str(body["messages"][-1]["content"]) for _, body in self.chats]  # type: ignore[index]


def shut_down(fake: FakeProxy, results: Path) -> None:
    """Leave the results file as a shutdown at the fake's kill would: what was on disk then (no
    `finally` ran), and a record cut off halfway through writing."""
    results.write_bytes(fake.results_at_kill + b'{"record": "answer", "profile": "qwen3.8-ma')


def fake_evaluation(fake: FakeProxy, results: ResultsFile, log: Path | None = None) -> Evaluation:
    proxy = Proxy(httpx.Client(transport=httpx.MockTransport(fake.handle)), "http://proxy.test")
    return Evaluation(
        proxy, CONFIG, results, DEFAULT_TURN_EFFORT, None, proxy_log=LogTail(log) if log else None
    )


def test_longmemeval_runs_each_profile_in_a_conversation_of_its_own(results_file: ResultsFile) -> None:
    fake = FakeProxy()
    evaluation = fake_evaluation(fake, results_file)

    for profile in ("qwen3.8-managed", "qwen3.8-fast"):
        evaluation.longmemeval(profile, LME_ITEM)

    conversations = {(conversation, body["model"]) for conversation, body in fake.chats}
    assert {model for _, model in conversations} == {"qwen3.8-managed", "qwen3.8-fast"}
    assert len({conversation for conversation, _ in conversations}) == 2
    assert [a.profile for a in results_file.read().answers] == ["qwen3.8-managed", "qwen3.8-fast"]


def test_an_answer_records_the_snippets_on_its_question_and_the_lookups_in_its_reply(
    results_file: ResultsFile,
) -> None:
    evaluation = fake_evaluation(FakeProxy(), results_file)

    evaluation.longmemeval("qwen3.8-managed", LME_ITEM)

    [answer] = results_file.read().answers
    assert answer.added == AdditionCounts(snippets=2, lookups=1)


async def test_a_run_killed_between_two_answers_resumes_without_asking_the_first_again(tmp_path: Path) -> None:
    log = tmp_path / "proxy.log"
    log.touch()
    reply_log = await logged_budget_cut(LOGGED_COMPLETION, "engine")
    path = tmp_path / "results.jsonl"
    # q1: its history in one piece, then the question. Killed at q2's second piece of history.
    first = FakeProxy(log=log, reply_log=reply_log, killed_at=4, results=path)
    with pytest.raises(Killed):
        fake_evaluation(first, ResultsFile.start(path, "run", "abc1234", OPTIONS), log).run(
            longmemeval_items=[LME_ITEM, LME_ITEM_2], longmemeval_profiles=["qwen3.8-managed"]
        )
    shut_down(first, path)

    second = FakeProxy(log=log, reply_log=reply_log)
    fake_evaluation(second, ResultsFile.resume(path, "def5678", OPTIONS), log).run(
        longmemeval_items=[LME_ITEM, LME_ITEM_2], longmemeval_profiles=["qwen3.8-managed"]
    )

    assert "Where did I park?" not in " ".join(second.asked())
    # q2's history was half fed in before the kill: it starts again, in a conversation of its own.
    assert {c for c, _ in second.chats}.isdisjoint({c for c, _ in first.chats})
    results = ResultsFile(path).read()
    assert [a.source for a in results.answers] == ["q1", "q2"]
    report = render(SETTINGS, CONFIG, results)
    assert "| qwen3.8-managed | - | - |" in report
    # q1's budget cut was logged before the kill, q2's after: both count.
    assert "| 2/2, 0 at a line end |" in report
    assert "in 2 parts" in report
    assert "Part 1:" in report and "1 answer, commit `abc1234`" in report
    assert "Part 2:" in report and "1 answer, commit `def5678`, resumed after qwen3.8-managed / q1" in report


async def test_a_planted_conversation_killed_between_two_questions_resumes_with_the_questions_left(
    tmp_path: Path,
) -> None:
    coding = next(c for c in PLANTED if c.name == "coding")
    log = tmp_path / "proxy.log"
    log.touch()
    reply_log = await logged_budget_cut(LOGGED_COMPLETION, "engine")
    path = tmp_path / "results.jsonl"
    # The conversation's turns, then its first question; killed at the second.
    first = FakeProxy(log=log, reply_log=reply_log, killed_at=len(coding.turns) + 2, results=path)
    with pytest.raises(Killed):
        fake_evaluation(first, ResultsFile.start(path, "run", "abc1234", OPTIONS), log).planted(
            "qwen3.8-managed", coding, filler_tokens=10
        )
    shut_down(first, path)

    second = FakeProxy(log=log, reply_log=reply_log)
    fake_evaluation(second, ResultsFile.resume(path, "abc1234", OPTIONS), log).planted(
        "qwen3.8-managed", coding, filler_tokens=10
    )

    # The turns are replayed, under a system prompt of the run's second part, so the replay
    # never continues the first part's stored conversation.
    system = second.chats[0][1]["messages"][0]["content"]  # type: ignore[index]
    assert "(Eval run run, part 2, qwen3.8-managed.)" in system
    assert second.asked()[len(coding.turns):] == [fact.question for fact in coding.facts[1:]]
    results = ResultsFile(path).read()
    assert [a.question for a in results.answers] == [fact.question for fact in coding.facts]
    # The turns count once, from the latest replay.
    assert [len(c) for c in results.turns["qwen3.8-managed"]] == [len(coding.turns)]
    # Every reply's budget cut counts, the first answer's logged before the kill among them.
    report = render(SETTINGS, CONFIG, results)
    replies = len(coding.turns) + len(coding.facts)
    assert f"| {replies}/{replies}, 0 at a line end |" in report


def test_a_run_s_options_must_be_the_same_to_resume_it(results_file: ResultsFile) -> None:
    with pytest.raises(ValueError, match="other options"):
        ResultsFile.resume(results_file.path, "abc1234", {"profiles": "qwen3.8-fast"})


def test_the_recall_report_gives_each_answer_s_snippets_and_lookups_and_their_mean_per_profile() -> None:
    results = RunResults(answers=[
        Answer("qwen3.8-managed", "longmemeval", "q1", "multi-session", "Q?", "A", Reply(content="A", ttft_s=1.0),
               judge_prompt="", compactions=8, correct=True, added=AdditionCounts(4, 1)),
        Answer("qwen3.8-managed", "longmemeval", "q2", "multi-session", "Q?", "A", Reply(content="B", ttft_s=2.0),
               judge_prompt="", compactions=8, correct=False, added=AdditionCounts(2, 0)),
    ])

    report = render(SETTINGS, CONFIG, results)

    assert (
        "| Profile | Planted facts | LongMemEval | Empty answers | Snippets per answer | Lookups per answer "
        "| TTFT median, planted turns (s) | TTFT median, LongMemEval questions (s) |"
    ) in report
    # No planted turns ran under it: no planted TTFT, and the questions' TTFT instead.
    assert "| qwen3.8-managed | - | 1/2 (50%) | 0/2 | 3.0 | 0.5 | - | 1.50 |" in report
    assert "| qwen3.8-managed | longmemeval | q1 | multi-session | yes | 4 | 1 |" in report
    assert "| qwen3.8-managed | longmemeval | q2 | multi-session | no | 2 | 0 |" in report


def test_the_recall_report_counts_each_profile_s_empty_answers(results_file: ResultsFile) -> None:
    # The model thinks its way to the answer, then ends its turn without writing it.
    fake_evaluation(FakeProxy(answer={"reasoning_content": "It's level 3. Final."}), results_file).longmemeval(
        "qwen3.8-managed", LME_ITEM
    )
    fake_evaluation(FakeProxy(), results_file).longmemeval("qwen3.8-fast", LME_ITEM)

    report = render(SETTINGS, CONFIG, results_file.read())

    assert "| Profile | Planted facts | LongMemEval | Empty answers | Snippets per answer |" in report
    assert "| qwen3.8-managed | - | - | 1/1, 1 left empty | 2.0 |" in report
    assert "| qwen3.8-fast | - | - | 0/1 | 2.0 |" in report


async def test_an_empty_answer_the_answer_retry_rescued_still_counts_as_one(results_file: ResultsFile) -> None:
    # The harness got the retry's answer; the proxy log says the reply was an empty answer first.
    fake_evaluation(FakeProxy(), results_file).longmemeval("qwen3.8-managed", LME_ITEM)
    results = results_file.read()
    [answer] = results.answers
    assert answer.reply.completion_id is not None
    results.proxy_log = await logged_answer_retry(answer.reply.completion_id)

    report = render(SETTINGS, CONFIG, results)

    assert "| qwen3.8-managed | - | - | 1/1, 0 left empty | 2.0 |" in report


def test_an_answer_cut_off_at_the_output_cap_while_thinking_is_not_an_empty_answer(results_file: ResultsFile) -> None:
    fake = FakeProxy(answer={"reasoning_content": "Level 3, or was it"}, finish="length")
    fake_evaluation(fake, results_file).longmemeval("qwen3.8-managed", LME_ITEM)

    report = render(SETTINGS, CONFIG, results_file.read())

    assert "| qwen3.8-managed | - | - | 0/1 | 2.0 |" in report


def test_the_recall_report_gives_each_answer_s_time_to_first_token() -> None:
    results = RunResults(answers=[
        Answer("qwen3.8-managed", "longmemeval", "q1", "multi-session", "Q?", "A", Reply(content="A", ttft_s=17.3),
               judge_prompt="", correct=True, added=AdditionCounts(4, 0)),
        Answer("qwen3.8-passthrough", "planted", "coding", "name", "Q?", "A", Reply(content="A"),
               judge_prompt="", correct=True),
    ])

    report = render(SETTINGS, CONFIG, results)

    assert "| Profile | Suite | Source | Kind | Right | Snippets | Lookups | TTFT (s) |" in report
    assert "| qwen3.8-managed | longmemeval | q1 | multi-session | yes | 4 | 0 | 17.30 |" in report
    # A reply with no time to first token recorded.
    assert "| qwen3.8-passthrough | planted | coding | name | yes | - | - | - |" in report


def test_the_recall_report_gives_each_answer_s_cached_and_processed_prompt_tokens() -> None:
    results = RunResults(answers=[
        Answer("qwen3.8-managed", "longmemeval", "q1", "multi-session", "Q?", "A",
               Reply(content="A", ttft_s=4.0, timings={"cache_n": 21000, "prompt_n": 1800}),
               judge_prompt="", correct=True, added=AdditionCounts(4, 0)),
        Answer("qwen3.8-managed", "longmemeval", "q2", "multi-session", "Q?", "A",
               Reply(content="A", ttft_s=9.0, timings={"cache_n": 0, "prompt_n": 23000}),
               judge_prompt="", correct=True, added=AdditionCounts(4, 0)),
    ])

    report = render(SETTINGS, CONFIG, results)

    assert "| TTFT (s) | Cached tokens | Processed tokens |" in report
    assert "| q1 | multi-session | yes | 4 | 0 | 4.00 | 21000 | 1800 |" in report
    # Beside the LongMemEval questions' median TTFT, the median of the prompt tokens they processed.
    assert "| TTFT median, LongMemEval questions (s) | Processed tokens median, LongMemEval questions |" in report
    assert "| - | 6.50 | 12400 |" in report


def test_the_recall_report_states_when_the_run_started_and_ended_and_how_long_it_took() -> None:
    results = RunResults(parts=[RunPart(started=datetime(2026, 12, 4, 9, 5), last_record=datetime(2026, 12, 4, 17, 2),
                                        answers=0, commit="abc1234")])
    settings = Settings(Path("x.toml"), 2500, "low", None, 0, ended=datetime(2026, 12, 4, 17, 17))

    report = render(settings, CONFIG, results)

    assert "Run: started 2026-12-04 09:05, ended 2026-12-04 17:17, took 8h 12m." in report


def test_a_resumed_run_s_time_leaves_out_the_time_it_was_stopped() -> None:
    results = RunResults(parts=[
        RunPart(started=datetime(2026, 12, 4, 9, 0), last_record=datetime(2026, 12, 4, 12, 10), answers=63,
                commit="abc1234"),
        RunPart(started=datetime(2026, 12, 4, 14, 0), last_record=datetime(2026, 12, 4, 18, 50), answers=40,
                commit="abc1234"),
    ])
    settings = Settings(Path("x.toml"), 2500, "low", None, 0, ended=datetime(2026, 12, 4, 19, 0))

    report = render(settings, CONFIG, results)

    # 3h 10m, then 5h 0m.
    assert (
        "Run: started 2026-12-04 09:00, ended 2026-12-04 19:00, took 8h 10m running (the time between parts "
        "left out), in 2 parts."
    ) in report
    assert "Part 1: 2026-12-04 09:00 to its last record at 2026-12-04 12:10, 63 answers" in report
    assert "Part 2: 2026-12-04 14:00 to 2026-12-04 19:00, 40 answers" in report


async def test_the_recall_report_counts_each_profile_s_budget_cuts_and_those_at_a_line_end() -> None:
    # Two planted turns and one answer: a turn cut at a line end, the answer cut by the engine.
    results = RunResults(
        answers=[Answer("qwen3.8-managed", "planted", "coding", "number", "Q?", "A",
                        Reply(completion_id="a1", content="A"), judge_prompt="", correct=True)],
        turns={"qwen3.8-managed": [[Reply(completion_id="t1"), Reply(completion_id="t2")]]},
        proxy_log=await logged_budget_cut("t2", "line_end") + await logged_budget_cut("a1", "engine")
        + await logged_budget_cut("other", "engine"),
    )

    report = render(SETTINGS, CONFIG, results)

    assert "| Loops ended | Budget cuts |" in report
    assert "| 0/2 | 2/3, 1 at a line end |" in report


def test_the_recall_report_records_the_commit_the_profiles_switches_and_the_retrieval_settings() -> None:
    results = RunResults(answers=[
        Answer(profile, "planted", "coding", "number", "Q?", "A", Reply(content="A"), judge_prompt="")
        for profile in ("qwen3.8-managed", "qwen3.8-passthrough")
    ])

    report = render(Settings(Path("x.toml"), 2500, "low", None, 2, commit="abc1234"), CONFIG, results)

    assert "Commit: `abc1234`." in report
    assert "`qwen3.8-managed`: retrieval on, lookup tool on" in report
    assert "`qwen3.8-passthrough`: passthrough" in report
    managed = CONFIG.managed
    assert (
        f"relevance floor {managed.retrieval_relevance_floor}, allowance {managed.retrieval_allowance_tokens} "
        f"tokens, clip window {managed.snippet_clip_chars} characters"
    ) in report
