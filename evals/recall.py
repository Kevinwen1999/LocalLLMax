"""Recall eval: how much of a long conversation survives compaction, measured on real hardware.

    python -m evals.recall [--config localllmax.toml] [--profiles a,b] [--longmemeval 6]
                           [--longmemeval-profiles a,b] [--resume RUN_ID]

Needs `python -m localllmax up` running, with the same config. Each answer goes to the run's
results file as it comes (evals/recall_results.py), beside the config's store; `--resume`, with
the run id and the options the run started with, carries on a run that was cut short, asking
only the questions it has no answer to yet. It:

1. replays the planted-fact conversations (evals/planted.py) under every profile, or the ones
   `--profiles` names. Long pastes push the facts through several compactions, one or two,
   or none. Each fact is then asked about on its own, as a branch of the final history, so
   one answer never sees another. The passthrough profile keeps the whole history and serves
   as the baseline without compaction.
2. runs a LongMemEval subset (Wu et al., ICLR 2025; data/longmemeval/longmemeval_s_cleaned.json,
   see the README for the download) through the managed profile, or each of the managed
   profiles `--longmemeval-profiles` names (such as ones that differ only in `retrieval` and
   `lookup_tool`). LongMemEval calls the chats of a question's history "sessions": they are
   fed in, oldest first, as one managed conversation per profile that compacts as it goes,
   and then the question is asked.
3. has the main model judge every answer in the results file, after all conversations (so
   judging never evicts their cache), with LongMemEval's own judge prompts and protocol. LongMemEval's published
   numbers use GPT-4o as the judge; here the judge is the model under test, so they compare
   only loosely.

The report in evals/reports/ gives recall per profile, per fact type and per number of
compactions the fact went through, alongside time to first token, cache-hit percentage and
loop rate, and each profile's empty answers (with those the answer retry rescued) and budget
cuts (with those at a line end, or a token or two past it), both from the proxy log. It lists every answer with the
retrieved snippets the proxy added to its question, the lookups the model made in it (read from
the admin transcript view), its time to first token and its cached and processed prompt tokens,
and every miss with its question, correct answer and the answer given. Its header says when the
run started and ended, and for a resumed run, when each part ran.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import httpx

from evals.planted import PLANTED, Fact, Filler, PlantedConversation, filler_text
from evals.recall_results import AdditionCounts, Answer, AnswerKey, ResultsFile, RunPart, RunResults
from evals.runtime import LogTail, Reply, mean_or_none, percent, read_reply, sse_events, utf8_console
from localllmax.config import Config, load_config
from localllmax.governor import BUDGET_REACHED_LOG, LOOP_ENDED_LOG
from localllmax.lookup import ANSWER_RETRY_LOG

LONGMEMEVAL_PATH = Path("data/longmemeval/longmemeval_s_cleaned.json")
LONGMEMEVAL_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "knowledge-update",
    "temporal-reasoning",
)
# A question's history is fed to the managed profile in pieces of about this many characters
# (some 6K tokens), each closed by a short request, and compaction finishes before the next
# piece, so the prompt never outgrows the main model's context.
INGEST_CHARS = 24_000
INGEST_REQUEST = "[End of this part of our chat history. Reply with just OK.]"
CONVERSATION_HEADER = "X-Conversation-Id"
# The kinds of addition the admin transcript view lists.
SNIPPETS_KIND = "retrieved_snippets"
LOOKUPS_KIND = "lookups"
# Each filler paste: large enough to push the first facts through several compactions, small
# enough that the passthrough baseline holds the whole conversation in the 64K context.
DEFAULT_FILLER_TOKENS = 2500
# Scripted turns think at most this much; questions think at each profile's own level.
DEFAULT_TURN_EFFORT = "low"
# The proxy log lines the report reads, by what they say.
REPORTED_LOGS = (LOOP_ENDED_LOG, BUDGET_REACHED_LOG, ANSWER_RETRY_LOG)


@dataclass
class Failure:
    profile: str
    source: str
    error: str


# --- Talking to the proxy ---------------------------------------------------------------


class Proxy:
    def __init__(self, client: httpx.Client, url: str) -> None:
        self.client = client
        self.url = url

    def chat(
        self, profile: str, messages: list[dict[str, Any]], *, conversation_id: str | None = None, **extra: Any
    ) -> tuple[Reply, str | None]:
        """A streamed request; the reply, and the managed conversation it went to."""
        body = {"model": profile, "messages": messages, "stream": True, "stream_options": {"include_usage": True}}
        headers = {CONVERSATION_HEADER: conversation_id} if conversation_id else {}
        started = time.perf_counter()
        with self.client.stream(
            "POST", f"{self.url}/v1/chat/completions", json={**body, **extra}, headers=headers
        ) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:300]}")
            reply = read_reply(sse_events(r), started)
            return reply, r.headers.get(CONVERSATION_HEADER)

    def wait_for_background(self) -> None:
        self.client.post(f"{self.url}/admin/background/wait").raise_for_status()

    def snapshots(self, conversation_id: str) -> list[dict[str, Any]]:
        r = self.client.get(f"{self.url}/admin/conversations/{conversation_id}/snapshots")
        r.raise_for_status()
        found: list[dict[str, Any]] = r.json()["snapshots"]
        return found

    def additions_on(self, conversation_id: str, asked_at: int) -> AdditionCounts | None:
        """What the proxy added for the question at position `asked_at` of the conversation (in
        the admin transcript view, which numbers messages as the chat does, system message
        first): the retrieved snippets on the question, and the lookups in the reply after it.
        None if the proxy keeps no such conversation."""
        r = self.client.get(f"{self.url}/admin/conversations/{conversation_id}/transcript")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        additions = {(a["seq"], a["kind"]): a for a in r.json().get("additions", [])}
        retrieved = additions.get((asked_at, SNIPPETS_KIND))
        looked_up = additions.get((asked_at + 1, LOOKUPS_KIND))
        return AdditionCounts(
            snippets=0 if retrieved is None else len(retrieved["snippets"]),
            lookups=0 if looked_up is None else len(looked_up["lookups"]),
        )


def as_echoed(reply: Reply) -> dict[str, Any]:
    """The reply as the harness sends it back on the next turn."""
    return {"role": "assistant", "content": reply.content, "reasoning_content": reply.reasoning}


def compactions_since(snapshots: list[dict[str, Any]], message_index: int) -> int:
    """How many compactions there have been since the message left the model's view."""
    return sum(1 for s in snapshots if s["compacted_through"] > message_index)


@dataclass
class Evaluation:
    """One part of a run: it asks every question the results file doesn't have an answer to yet,
    and writes each answer there as it comes."""

    proxy: Proxy
    config: Config
    results: ResultsFile
    # The reasoning_effort for scripted turns (never raising a profile that thinks less), and
    # for questions (None: each profile's own default, which is what's being measured).
    turn_effort: str
    question_effort: str | None
    # The proxy's log, whose lines the report reads are copied into the results file.
    proxy_log: LogTail | None = None
    failures: list[Failure] = field(default_factory=list)
    # What earlier parts of the run answered, never asked again.
    answered: set[AnswerKey] = field(init=False)

    def __post_init__(self) -> None:
        self.answered = {answer.key for answer in self.results.read().answers}

    @property
    def resumed_part(self) -> int | None:
        """Which part of the run goes on, after a resume. The eval's conversations name it, so a
        part never continues one an earlier part left half done."""
        return self.results.part if self.results.part > 1 else None

    def run(
        self, *, planted_profiles: Iterable[str] = (), filler_tokens: int = DEFAULT_FILLER_TOKENS,
        longmemeval_items: Iterable[dict[str, Any]] = (), longmemeval_profiles: Iterable[str] = (),
    ) -> None:
        """Every planted conversation under each of `planted_profiles`, then the LongMemEval
        items under each of `longmemeval_profiles`."""
        for profile in planted_profiles:
            for conversation in PLANTED:
                self.attempt(profile, conversation.name, partial(self.planted, profile, conversation, filler_tokens))
        items = list(longmemeval_items)
        # One profile at a time, so each profile's conversations stay warm in the cache.
        for profile in longmemeval_profiles:
            for item in items:
                self.attempt(profile, item["question_id"], partial(self.longmemeval, profile, item))

    def turn_thinking(self, profile: str) -> dict[str, Any]:
        if self.config.profiles[profile].default_thinking_level == "off":
            return {}
        return {"reasoning_effort": self.turn_effort}

    def question_thinking(self) -> dict[str, Any]:
        return {"reasoning_effort": self.question_effort} if self.question_effort else {}

    def attempt(self, profile: str, source: str, run: Callable[[], None]) -> None:
        """Run one conversation; a failure is reported, and the rest of the eval goes on."""
        try:
            run()
        except (httpx.HTTPError, RuntimeError) as exc:
            print(f"  FAILED {profile} {source}: {exc}")
            self.failures.append(Failure(profile, source, str(exc)))
        finally:
            self.keep_proxy_log()

    def keep_proxy_log(self) -> None:
        """Copy the proxy log lines the report reads, written since the last copy, into the
        results file: after a resume, the earlier part's lines are only there. Done after every
        record, since a shutdown runs no `finally`."""
        if self.proxy_log is not None:
            lines = self.proxy_log.read_new().splitlines(keepends=True)
            self.results.record_proxy_log("".join(line for line in lines if any(m in line for m in REPORTED_LOGS)))

    def record(self, answer: Answer) -> None:
        self.results.record_answer(answer)
        self.answered.add(answer.key)
        # The reply's own lines (an answer retry, a budget cut) are logged before it ends.
        self.keep_proxy_log()

    # --- 1. Planted facts ---------------------------------------------------------------

    def planted(self, profile: str, conversation: PlantedConversation, filler_tokens: int) -> None:
        facts = [f for f in conversation.facts
                 if AnswerKey(profile, "planted", conversation.name, f.question) not in self.answered]
        if not facts:
            print(f"  {profile} {conversation.name}: answered before the resume")
            return
        # A system prompt of its own, so this run never matches an earlier run's stored
        # conversation, nor this run's from before a resume.
        part = f", part {self.resumed_part}" if self.resumed_part else ""
        system = f"{conversation.system}\n\n(Eval run {self.results.run_id}{part}, {profile}.)"
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        planted_at: dict[Fact, int] = {}
        replies: list[Reply] = []
        conversation_id = None
        try:
            for number, turn in enumerate(conversation.turns, start=1):
                if isinstance(turn, Filler):
                    text = filler_text(conversation, turn, filler_tokens)
                else:
                    text = turn.text
                    planted_at.update({fact: len(messages) for fact in turn.facts})
                messages.append({"role": "user", "content": text})
                reply, conversation_id = self.proxy.chat(profile, messages, **self.turn_thinking(profile))
                replies.append(reply)
                messages.append(as_echoed(reply))
                print(f"  {profile} {conversation.name} turn {number}: ttft={reply.ttft_s or 0:.2f}s "
                      f"hit={percent(reply.cache_hit)}")
        finally:
            # A conversation that failed partway counts the turns it got through.
            self.results.record_turns(profile, conversation.name, replies)
            self.keep_proxy_log()

        for fact in facts:
            compactions = None
            if conversation_id is not None:
                # Every question sees the memory as compaction has settled it, and counts that.
                self.proxy.wait_for_background()
                compactions = compactions_since(self.proxy.snapshots(conversation_id), planted_at[fact])
            # Each question is a branch of the final history: the answers never see each other.
            reply, branch = self.proxy.chat(
                profile, [*messages, {"role": "user", "content": fact.question}], **self.question_thinking()
            )
            added = self.proxy.additions_on(branch, len(messages)) if branch is not None else None
            self.record(Answer(
                profile, "planted", conversation.name, fact.kind, fact.question, fact.answer, reply,
                judge_prompt=judge_template(fact.kind).format(fact.question, fact.answer, reply.content),
                compactions=compactions, added=added,
            ))
            print(f"    asked ({fact.kind}, {compactions} compactions): {fact.question}")

    # --- 2. LongMemEval -----------------------------------------------------------------

    def longmemeval(self, profile: str, item: dict[str, Any]) -> None:
        if AnswerKey(profile, "longmemeval", item["question_id"], item["question"]) in self.answered:
            print(f"  longmemeval {item['question_id']} under {profile}: answered before the resume")
            return
        # Each profile its own conversation: the profiles differ in what they add to it. After a
        # resume, a new one, never the one an earlier part may have left with half the history.
        part = f"-part{self.resumed_part}" if self.resumed_part else ""
        conversation_id = f"lme-{self.results.run_id}{part}-{profile}-{item['question_id']}"
        messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a helpful assistant."}]
        pending: list[dict[str, Any]] = []
        sessions = list(zip(item["haystack_sessions"], item["haystack_dates"]))
        for number, (session, date) in enumerate(sessions, start=1):
            pending += session_messages(session, date)
            if sum(len(m["content"]) for m in pending) < INGEST_CHARS and number < len(sessions):
                continue
            messages += [*pending, {"role": "user", "content": INGEST_REQUEST}]
            pending.clear()
            reply, _ = self.proxy.chat(
                profile, messages, conversation_id=conversation_id, max_tokens=16, reasoning_effort="none"
            )
            messages.append({"role": "assistant", "content": reply.content})
            self.proxy.wait_for_background()
            print(f"  longmemeval {item['question_id']}: {number}/{len(sessions)} sessions in")

        question = f"[Today is {item['question_date']}.] {item['question']}"
        reply, _ = self.proxy.chat(
            profile, [*messages, {"role": "user", "content": question}],
            conversation_id=conversation_id, **self.question_thinking(),
        )
        expected = str(item["answer"])  # some answers are numbers
        template = JUDGE_ABSTENTION if is_abstention(item) else judge_template(item["question_type"])
        added = self.proxy.additions_on(conversation_id, len(messages))
        self.record(Answer(
            profile, "longmemeval", item["question_id"], item["question_type"], item["question"], expected, reply,
            judge_prompt=template.format(item["question"], expected, reply.content),
            compactions=len(self.proxy.snapshots(conversation_id)), added=added,
        ))
        print(f"    asked ({item['question_type']}): {item['question']}")


def is_abstention(item: dict[str, Any]) -> bool:
    """LongMemEval marks its unanswerable questions by the id."""
    return str(item["question_id"]).endswith("_abs")


def longmemeval_subset(path: Path, count: int) -> list[dict[str, Any]]:
    """`count` questions, taking each question type in turn (lowest question id first), so a
    small subset covers every type."""
    items = sorted(json.loads(path.read_text(encoding="utf-8")), key=lambda item: item["question_id"])
    by_type = {kind: [item for item in items if item["question_type"] == kind] for kind in LONGMEMEVAL_TYPES}
    chosen: list[dict[str, Any]] = []
    while len(chosen) < count and any(by_type.values()):
        for kind in LONGMEMEVAL_TYPES:
            if by_type[kind] and len(chosen) < count:
                chosen.append(by_type[kind].pop(0))
    return chosen


def session_messages(session: list[dict[str, Any]], date: str) -> list[dict[str, Any]]:
    """One of LongMemEval's sessions as chat messages, its date written into the first user message."""
    turns = [{"role": t["role"], "content": str(t["content"])} for t in session]
    marker = f"[Chat session on {date}]"
    if turns and turns[0]["role"] == "user":
        turns[0] = {**turns[0], "content": f"{marker}\n{turns[0]['content']}"}
        return turns
    return [{"role": "user", "content": marker}, *turns]


# --- 3. Judging -------------------------------------------------------------------------

# The judge prompts of LongMemEval's evaluate_qa.py (github.com/xiaowu0162/LongMemEval, MIT
# licence), verbatim.
JUDGE_DEFAULT = (
    "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
    "contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or "
    "contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: "
    "{}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
)
JUDGE_TEMPORAL = (
    "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
    "contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or "
    "contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one "
    "errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model "
    "makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. "
    "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no "
    "only."
)
JUDGE_KNOWLEDGE_UPDATE = (
    "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
    "contains the correct answer. Otherwise, answer no. If the response contains some previous information along "
    "with an updated answer, the response should be considered as correct as long as the updated answer is the "
    "required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? "
    "Answer yes or no only."
)
JUDGE_PREFERENCE = (
    "I will give you a question, a rubric for desired personalized response, and a response from a model. Please "
    "answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to "
    "reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's "
    "personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response "
    "correct? Answer yes or no only."
)
JUDGE_ABSTENTION = (
    "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the "
    "model correctly identifies the question as unanswerable. The model could say that the information is "
    "incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\n"
    "Explanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer "
    "yes or no only."
)
# The judge prompt for each LongMemEval question type and planted fact type; any other gets
# the default. An updated fact is judged as LongMemEval judges a knowledge update.
JUDGES = {
    "temporal-reasoning": JUDGE_TEMPORAL,
    "knowledge-update": JUDGE_KNOWLEDGE_UPDATE,
    "updated": JUDGE_KNOWLEDGE_UPDATE,
    "single-session-preference": JUDGE_PREFERENCE,
}


def judge_template(kind: str) -> str:
    return JUDGES.get(kind, JUDGE_DEFAULT)


def judge(client: httpx.Client, engine: str, answers: list[Answer]) -> None:
    """The main model, thinking off, answers each judge prompt yes or no, as LongMemEval's
    judge does: temperature 0, at most 10 tokens, and 'yes' anywhere in the reply."""
    for answer in answers:
        r = client.post(
            f"{engine}/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": answer.judge_prompt}],
                "temperature": 0,
                "max_tokens": 10,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        r.raise_for_status()
        verdict = r.json()["choices"][0]["message"].get("content") or ""
        answer.correct = "yes" in verdict.lower()


# --- Report -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """What a run was configured with, for the report's header."""

    config_path: Path
    filler_tokens: int
    turn_effort: str
    question_effort: str | None
    longmemeval_count: int
    # The code that wrote the report; for a resumed run, the header lists each part's too.
    commit: str = "unknown"
    # When the run ended: its report written.
    ended: datetime | None = None


def run_time_lines(parts: list[RunPart], ended: datetime | None) -> list[str]:
    """When the run started and ended, and how long it took, for the report's header. A resumed
    run took the time its parts ran, each up to its last record, and the last up to `ended`."""
    if not parts:
        return ["Run: start and end not recorded.", ""]
    ends = [part.last_record for part in parts[:-1]] + [ended or parts[-1].last_record]
    took = sum(((end - part.started).total_seconds() for part, end in zip(parts, ends)), 0.0)
    minutes = round(took / 60)
    line = (f"Run: started {parts[0].started:%Y-%m-%d %H:%M}, ended {ends[-1]:%Y-%m-%d %H:%M}, "
            f"took {minutes // 60}h {minutes % 60}m")
    if len(parts) == 1:
        return [f"{line}.", ""]
    out = [f"{line} running (the time between parts left out), in {len(parts)} parts. The run was stopped "
           "and resumed: the engine's cache started cold at each resume, so the first turns' TTFT and cache "
           "hits after it can differ. A planted conversation stopped between its questions is replayed to ask "
           "the rest, its turns then counted from the replay.", ""]
    for number, (part, end) in enumerate(zip(parts, ends), start=1):
        until = f"its last record at {end:%Y-%m-%d %H:%M}" if number < len(parts) else f"{end:%Y-%m-%d %H:%M}"
        answers = f"{part.answers} answer" + ("" if part.answers == 1 else "s")
        resumed = f", resumed after {part.resumed_after}" if part.resumed_after else ""
        out.append(f"- Part {number}: {part.started:%Y-%m-%d %H:%M} to {until}, {answers}, "
                   f"commit `{part.commit}`{resumed}.")
    return [*out, ""]


def recall_cell(answers: list[Answer]) -> str:
    """Right out of judged, as a table cell."""
    judged = [a for a in answers if a.correct is not None]
    if not judged:
        return "-"
    right = sum(a.correct is True for a in judged)
    return f"{right}/{len(judged)} ({right / len(judged):.0%})"


def mean_cell(values: list[float | None], digits: int = 1) -> str:
    """The mean of the values that are known, as a table cell."""
    known = [value for value in values if value is not None]
    return f"{statistics.mean(known):.{digits}f}" if known else "-"


def median_cell(values: list[float | None] | list[int | None], digits: int = 2) -> str:
    """The median of the values that are known, as a table cell: seconds to 2 places by default,
    token counts with `digits` 0."""
    known = [value for value in values if value is not None]
    return f"{statistics.median(known):.{digits}f}" if known else "-"


def seconds_cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def verdict_cell(correct: bool | None) -> str:
    return "-" if correct is None else "yes" if correct else "no"


def count_cell(count: int | None) -> str:
    return "-" if count is None else str(count)


def profile_line(name: str, config: Config) -> str:
    """A profile and the switches that tell it apart, for the report's header."""
    profile = config.profiles[name]
    if profile.kind != "managed":
        return f"`{name}`: {profile.kind}"
    switches = (("retrieval", profile.retrieval), ("lookup tool", profile.lookup_tool))
    return f"`{name}`: " + ", ".join(f"{switch} {'on' if on else 'off'}" for switch, on in switches)


def compaction_bucket(answer: Answer) -> str:
    if answer.compactions is None:
        return "no compaction (passthrough)"
    if answer.compactions == 0:
        return "0: still in view"
    return "1 compaction" if answer.compactions == 1 else "2+ compactions"


def recall_table(title: str, answers: list[Answer], key: Callable[[Answer], str], profiles: list[str]) -> list[str]:
    """Recall for each value of `key` (rows) and each profile (columns)."""
    rows: dict[str, list[Answer]] = defaultdict(list)
    for answer in answers:
        rows[key(answer)].append(answer)
    out = [f"### {title}", "", "| | " + " | ".join(profiles) + " |", "|---|" + "---|" * len(profiles)]
    for name, row in sorted(rows.items()):
        out.append(f"| {name} | " + " | ".join(recall_cell([a for a in row if a.profile == p]) for p in profiles) + " |")
    return [*out, ""]


def logged_lines(proxy_log: str, marker: str, id_after: str) -> dict[str, str]:
    """The proxy's `marker` lines, by the completion id read from right after `id_after` in each."""
    return {line.split(id_after)[1].split()[0]: line for line in proxy_log.splitlines()
            if marker in line and id_after in line}


def logged_replies(proxy_log: str, marker: str, id_after: str) -> set[str]:
    """The completion ids of the replies the proxy logged a `marker` line for."""
    return set(logged_lines(proxy_log, marker, id_after))


def loop_ended_replies(proxy_log: str) -> set[str]:
    """The completion ids of the replies whose thinking the thinking governor ended as a loop, as
    the proxy logs them."""
    return logged_replies(proxy_log, LOOP_ENDED_LOG, "completion=")


def loops_ended(replies: Iterable[Reply], proxy_log: str) -> int:
    ended = loop_ended_replies(proxy_log)
    return sum(1 for reply in replies if reply.completion_id in ended)


def budget_cuts(proxy_log: str) -> dict[str, str]:
    """Each reply the reasoning budget cut, by completion id, and where the cut came, as the
    proxy logs it (see ThinkingWatcher): `line_end`, `engine`, or "" from a proxy that didn't log it."""
    return {
        completion: line.split(" cut=")[1].split()[0] if " cut=" in line else ""
        for completion, line in logged_lines(proxy_log, BUDGET_REACHED_LOG, "completion=").items()
    }


def budget_cuts_cell(replies: list[Reply], proxy_log: str) -> str:
    """How many of the replies the reasoning budget cut, and how many of those at a line end."""
    cuts = budget_cuts(proxy_log)
    cut = [cuts[r.completion_id] for r in replies if r.completion_id in cuts]
    at_line_end = sum(where == "line_end" for where in cut)
    return f"{len(cut)}/{len(replies)}" + (f", {at_line_end} at a line end" if cut else "")


def empty_answers_cell(answers: list[Answer], proxy_log: str) -> str:
    """How many of the answers were empty answers, whether or not the answer retry then got the
    model to write one, and how many reached the harness empty."""
    if not answers:
        return "-"
    retried = logged_replies(proxy_log, ANSWER_RETRY_LOG, f"{ANSWER_RETRY_LOG} ")
    empty = [a for a in answers if a.reply.is_empty_answer or a.reply.completion_id in retried]
    left = sum(a.reply.is_empty_answer for a in answers)
    return f"{len(empty)}/{len(answers)}" + (f", {left} left empty" if empty else "")


def render(settings: Settings, config: Config, results: RunResults, failures: Iterable[Failure] = ()) -> str:
    answers = results.answers
    proxy_log = results.proxy_log
    profiles = sorted({a.profile for a in answers} | set(results.turns))
    planted = [a for a in answers if a.suite == "planted"]
    longmemeval = [a for a in answers if a.suite == "longmemeval"]
    managed = config.managed
    failures = list(failures)
    out = [
        f"# Recall eval {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Config: `{settings.config_path}`. Filler pastes: {settings.filler_tokens} tokens. Scripted turns: "
        f"`reasoning_effort` {settings.turn_effort} (unless the profile has thinking off). Questions: "
        f"{settings.question_effort or 'the default thinking level of each profile'}. LongMemEval questions: "
        f"{settings.longmemeval_count}. The judge is the main model, not LongMemEval's GPT-4o, so those numbers "
        "compare only loosely with published ones.",
        "",
        *run_time_lines(results.parts, settings.ended),
        f"Commit: `{settings.commit}`. Retrieval: relevance floor {managed.retrieval_relevance_floor}, allowance "
        f"{managed.retrieval_allowance_tokens} tokens, clip window {managed.snippet_clip_chars} characters, "
        f"short queries under {managed.short_query_chars} characters; at most {managed.max_lookups_per_reply} "
        "lookups per reply.",
        "",
        "Profiles: " + "; ".join(profile_line(p, config) for p in profiles if p in config.profiles)
        + ".",
        "",
        "## Per profile",
        "",
        "TTFT (planted turns), cache hits and loops are over the planted conversations' turns; cache hits leave "
        "out each conversation's first turn. TTFT (LongMemEval questions) is over the questions asked after each "
        "history.",
        "",
        "Empty answers: answers in which the model thought, then ended of its own accord with no text, "
        "including those the answer retry then got an answer for (from the proxy log); how many of them "
        "reached the harness empty follows. Snippets per answer: retrieved snippets the proxy added to the "
        "question; lookups per answer: lookup tool calls in the answer (both means over the profile's answers).",
        "",
        "Budget cuts: planted turns and answers whose thinking the reasoning budget ended (from the proxy "
        "log), out of all of them, and how many of those were cut at a line end rather than by the engine "
        "(a line-end cut lands there or a token or two past it).",
        "",
        "| Profile | Planted facts | LongMemEval | Empty answers | Snippets per answer | Lookups per answer "
        "| TTFT median, planted turns (s) | TTFT median, LongMemEval questions (s) "
        "| Processed tokens median, LongMemEval questions | Cache hit, turns 2+ | Loops ended | Budget cuts |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for profile in profiles:
        conversations = results.turns.get(profile, [])
        replies = [r for c in conversations for r in c]
        hits = [h for c in conversations for r in c[1:] if (h := r.cache_hit) is not None]
        own = [a for a in answers if a.profile == profile]
        longmemeval_replies = [a.reply for a in own if a.suite == "longmemeval"]
        added = [a.added for a in own if a.added is not None]
        out.append(
            f"| {profile} | {recall_cell([a for a in own if a.suite == 'planted'])} | "
            f"{recall_cell([a for a in own if a.suite == 'longmemeval'])} | "
            f"{empty_answers_cell(own, proxy_log)} | "
            f"{mean_cell([a.snippets for a in added])} | {mean_cell([a.lookups for a in added])} | "
            f"{median_cell([r.ttft_s for r in replies])} | "
            f"{median_cell([r.ttft_s for r in longmemeval_replies])} | "
            f"{median_cell([r.processed_tokens for r in longmemeval_replies], digits=0)} | "
            f"{percent(mean_or_none(hits, 2))} | {loops_ended(replies, proxy_log)}/{len(replies)} | "
            f"{budget_cuts_cell([*replies, *(a.reply for a in own)], proxy_log)} |"
        )
    out += [""]
    if planted:
        out += ["## Planted facts", ""]
        out += recall_table(
            "By fact type (facts out of view when asked; all facts for passthrough)",
            [a for a in planted if a.compactions != 0], lambda a: a.kind, profiles,
        )
        out += recall_table("By compactions the fact went through", planted, compaction_bucket, profiles)
    if longmemeval:
        out += ["## LongMemEval", ""]
        out += recall_table(
            "By question type", longmemeval, lambda a: a.kind + (" (abstention)" if a.source.endswith("_abs") else ""),
            profiles,
        )
    out += [
        "## Answers",
        "",
        "Cached and processed tokens: the question's prompt tokens the engine found in its cache, and those "
        "it had to process.",
        "",
        "| Profile | Suite | Source | Kind | Right | Snippets | Lookups | TTFT (s) | Cached tokens | Processed tokens |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *(
            f"| {a.profile} | {a.suite} | {a.source} | {a.kind} | {verdict_cell(a.correct)} | "
            f"{count_cell(a.added.snippets if a.added else None)} | {count_cell(a.added.lookups if a.added else None)} | "
            f"{seconds_cell(a.reply.ttft_s)} | {count_cell(a.reply.cached_tokens)} | "
            f"{count_cell(a.reply.processed_tokens)} |"
            for a in answers
        ),
        "",
    ]
    if failures:
        out += ["## Failed conversations", ""]
        out += [f"- {f.profile} / {f.source}: {f.error}" for f in failures]
        out += [""]
    out += ["## Misses", ""]
    misses = [a for a in answers if a.correct is False]
    if not misses:
        out += ["None.", ""]
    for a in misses:
        compactions = "" if a.compactions is None else f", {a.compactions} compactions"
        out += [
            f"### {a.profile} / {a.source} / {a.kind}{compactions}",
            "",
            f"- **Question:** {a.question}",
            f"- **Correct answer:** {a.expected}",
            f"- **Answer given:** {' '.join(a.reply.content.split())[:600]}",
            "",
        ]
    return "\n".join(out)


def current_commit() -> str:
    """The commit the eval runs from, and whether the working tree differs from it."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit.stdout.strip() + (" (with uncommitted changes)" if dirty.stdout.strip() else "")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.recall")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    parser.add_argument("--profiles", help="comma-separated profiles for the planted facts (default: all)")
    parser.add_argument("--turn-effort", default=DEFAULT_TURN_EFFORT, help="reasoning_effort for scripted turns")
    parser.add_argument("--question-effort", help="reasoning_effort for questions (default: each profile's own)")
    parser.add_argument("--filler-tokens", type=int, default=DEFAULT_FILLER_TOKENS, help="size of each filler paste")
    parser.add_argument("--longmemeval", type=int, default=6, help="LongMemEval questions to run (0 to skip)")
    parser.add_argument(
        "--longmemeval-profiles",
        default="qwen3.8-managed",
        help="comma-separated managed profiles to run LongMemEval under, each in conversations of its own",
    )
    parser.add_argument("--skip-planted", action="store_true")
    parser.add_argument(
        "--resume", metavar="RUN_ID",
        help="carry on an interrupted run (its report's id), with the options it started with",
    )
    args = parser.parse_args()
    utf8_console()

    config = load_config(args.config)
    commit = current_commit()
    # What the run asks, which a resume must ask the same.
    options = {name: getattr(args, name) for name in (
        "profiles", "turn_effort", "question_effort", "filler_tokens", "longmemeval", "longmemeval_profiles",
        "skip_planted",
    )}
    run_id = args.resume or f"{datetime.now():%Y%m%d-%H%M%S}"
    path = results_path(config, run_id)
    try:
        if args.resume:
            results = ResultsFile.resume(path, commit, options)
        else:
            results = ResultsFile.start(path, run_id, commit, options)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"results: {path}" + (f" (part {results.part})" if args.resume else ""))

    with httpx.Client(timeout=1800) as client:
        proxy = Proxy(client, f"http://{config.proxy.host}:{config.proxy.port}")
        evaluation = Evaluation(proxy, config, results, args.turn_effort, args.question_effort,
                                proxy_log=LogTail(config.log_file("proxy")))
        available = [m["id"] for m in client.get(f"{proxy.url}/v1/models").json()["data"]]
        items: list[dict[str, Any]] = []
        if args.longmemeval:
            if not LONGMEMEVAL_PATH.exists():
                raise SystemExit(f"{LONGMEMEVAL_PATH} is missing; see the README for the download.")
            items = longmemeval_subset(LONGMEMEVAL_PATH, args.longmemeval)
        evaluation.run(
            planted_profiles=[] if args.skip_planted else args.profiles.split(",") if args.profiles else available,
            filler_tokens=args.filler_tokens,
            longmemeval_items=items,
            longmemeval_profiles=args.longmemeval_profiles.split(",") if items else [],
        )
        time.sleep(1)  # let the proxy flush its log
        evaluation.keep_proxy_log()
        # Judged and reported from the results file: a resumed run's answers are all there.
        recorded = results.read()
        print(f"judging {len(recorded.answers)} answers")
        judge(client, config.upstreams["main"].url, recorded.answers)

    settings = Settings(
        args.config, args.filler_tokens, args.turn_effort, args.question_effort, args.longmemeval,
        commit=commit, ended=datetime.now(),
    )
    report_dir = Path("evals/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / f"recall-{run_id}.md"
    report.write_text(render(settings, config, recorded, evaluation.failures), encoding="utf-8")
    print(f"report: {report}")


def results_path(config: Config, run_id: str) -> Path:
    """Where a run's results file goes: beside the store its conversations go to."""
    store = config.store_path
    return store.with_name(f"{store.stem}-recall-{run_id}.jsonl")


if __name__ == "__main__":
    main()
