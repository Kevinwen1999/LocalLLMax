"""Recall eval: how much of a long conversation survives compaction, measured on real hardware.

    python -m evals.recall [--config localllmax.toml] [--profiles a,b] [--longmemeval 6]

Needs `python -m localllmax up` running. It:

1. replays the planted-fact conversations (evals/planted.py) under every profile, or the ones
   `--profiles` names. Long pastes push the early turns through one compaction and then
   several. Each fact is then asked about on its own, as a branch of the final history, so
   one answer can't help another. The passthrough profile keeps the whole history and serves
   as the no-compaction baseline.
2. runs a LongMemEval subset (Wu et al., ICLR 2025; data/longmemeval/longmemeval_s_cleaned.json,
   see the README for the download) through the managed profile. Each question's chat history
   is fed in session by session, as one managed conversation that compacts as it goes, and
   then the question is asked.
3. has the main model judge every answer (after all conversations, so judging never evicts
   their cache), with LongMemEval's own judge prompts.

The report in evals/reports/ gives recall per profile, per fact type and per number of
compactions the fact went through, alongside time to first token and cache-hit percentage,
and lists every miss with its fact, question and answer.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from evals.planted import PLANTED, Fact, Filler, PlantedConversation, filler_text
from evals.runtime import Reply, mean_or_none, percent, read_reply
from localllmax.config import load_config

LONGMEMEVAL_PATH = Path("data/longmemeval/longmemeval_s_cleaned.json")
LONGMEMEVAL_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "knowledge-update",
    "temporal-reasoning",
)
# The chat history fed to the managed profile in pieces of about this many characters (some
# 6K tokens), each closed by a short request, so the prompt never outgrows what compaction
# brings back under the trigger.
INGEST_CHARS = 24_000
INGEST_REQUEST = "[End of this part of our chat history. Reply with just OK.]"
CONVERSATION_HEADER = "X-Conversation-Id"


@dataclass
class Answer:
    """One question asked of a profile, and what it answered."""

    profile: str
    source: str  # the planted conversation, or the LongMemEval question id
    kind: str  # the fact type, or the LongMemEval question type
    question: str
    expected: str
    reply: Reply
    # How many compactions the fact went through before it was asked about (None: not managed).
    compactions: int | None = None
    judge_prompt: str = ""
    correct: bool | None = None


@dataclass
class Run:
    answers: list[Answer] = field(default_factory=list)
    # Every conversation turn's reply, for time to first token and cache hits.
    turns: dict[str, list[Reply]] = field(default_factory=lambda: defaultdict(list))


# --- Talking to the proxy ---------------------------------------------------------------


class Proxy:
    def __init__(self, client: httpx.Client, url: str) -> None:
        self.client = client
        self.url = url

    def chat(self, profile: str, messages: list[dict[str, Any]], **extra: Any) -> tuple[Reply, str | None]:
        """A streamed request; the reply and the managed conversation it went to."""
        body = {"model": profile, "messages": messages, "stream": True, "stream_options": {"include_usage": True}}
        headers = {}
        if conversation := extra.pop("conversation_id", None):
            headers[CONVERSATION_HEADER] = conversation
        body.update(extra)
        started = time.perf_counter()
        with self.client.stream("POST", f"{self.url}/v1/chat/completions", json=body, headers=headers) as r:
            r.raise_for_status()
            conversation_id = r.headers.get(CONVERSATION_HEADER)
            reply = read_reply(_events(r), started)
        return reply, conversation_id

    def wait_for_background(self) -> None:
        self.client.post(f"{self.url}/admin/background/wait").raise_for_status()

    def snapshots(self, conversation_id: str) -> list[dict[str, Any]]:
        r = self.client.get(f"{self.url}/admin/conversations/{conversation_id}/snapshots")
        r.raise_for_status()
        found: list[dict[str, Any]] = r.json()["snapshots"]
        return found


def _events(response: httpx.Response) -> Any:
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            yield json.loads(line[len("data: "):])


def echoed(reply: Reply) -> dict[str, Any]:
    """The reply as the harness sends it back next turn."""
    return {"role": "assistant", "content": reply.content, "reasoning_content": reply.reasoning}


def compactions_since(snapshots: list[dict[str, Any]], message_index: int) -> int:
    """How many compactions there have been since the message left the model's view."""
    return sum(1 for s in snapshots if s["compacted_through"] > message_index)


# --- 1. Planted facts -------------------------------------------------------------------


def run_planted(
    proxy: Proxy, run: Run, profile: str, conversation: PlantedConversation, run_id: str, filler_tokens: int,
    reasoning: dict[str, Any],
) -> None:
    # A system prompt of its own, so this run never matches an earlier one's stored conversation.
    system = f"{conversation.system}\n\n(Eval run {run_id}, {profile}.)"
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    planted_at: dict[Fact, int] = {}
    conversation_id = None
    for number, turn in enumerate(conversation.turns, start=1):
        text = filler_text(conversation, turn, filler_tokens) if isinstance(turn, Filler) else turn.text
        if not isinstance(turn, Filler):
            planted_at.update({fact: len(messages) for fact in turn.facts})
        messages.append({"role": "user", "content": text})
        reply, conversation_id = proxy.chat(profile, messages, **reasoning)
        run.turns[profile].append(reply)
        messages.append(echoed(reply))
        print(f"  {profile} {conversation.name} turn {number}: ttft={reply.ttft_s or 0:.2f}s hit={percent(reply.cache_hit)}")

    snapshots: list[dict[str, Any]] = []
    if conversation_id is not None:
        proxy.wait_for_background()  # let the last compaction land, so every question sees the same memory
        snapshots = proxy.snapshots(conversation_id)
    for fact in conversation.facts:
        # Each question is a branch of the final history: the answers never see each other.
        reply, _ = proxy.chat(profile, [*messages, {"role": "user", "content": fact.question}], **reasoning)
        compactions = compactions_since(snapshots, planted_at[fact]) if conversation_id else None
        run.answers.append(
            Answer(profile, conversation.name, fact.kind, fact.question, fact.answer, reply, compactions,
                   judge_prompt=planted_judge_prompt(fact, reply.content))
        )
        print(f"    asked ({fact.kind}, {compactions} compactions): {fact.question}")


def planted_judge_prompt(fact: Fact, response: str) -> str:
    template = JUDGE_KNOWLEDGE_UPDATE if fact.kind == "updated" else JUDGE_DEFAULT
    return template.format(fact.question, fact.answer, response)


# --- 2. LongMemEval ---------------------------------------------------------------------


def longmemeval_subset(path: Path, count: int) -> list[dict[str, Any]]:
    """`count` questions, taking each question type in turn (lowest question id first), so a
    small subset covers every type. Abstention questions are left out."""
    items = sorted(
        (item for item in json.loads(path.read_text(encoding="utf-8")) if not item["question_id"].endswith("_abs")),
        key=lambda item: item["question_id"],
    )
    by_type = {kind: [item for item in items if item["question_type"] == kind] for kind in LONGMEMEVAL_TYPES}
    chosen: list[dict[str, Any]] = []
    while len(chosen) < count and any(by_type.values()):
        for kind in LONGMEMEVAL_TYPES:
            if by_type[kind] and len(chosen) < count:
                chosen.append(by_type[kind].pop(0))
    return chosen


def session_messages(session: list[dict[str, Any]], date: str) -> list[dict[str, Any]]:
    """A haystack session as chat messages, its date written into the first user message."""
    turns = [{"role": t["role"], "content": str(t["content"])} for t in session]
    marker = f"[Chat session on {date}]"
    if turns and turns[0]["role"] == "user":
        turns[0] = {**turns[0], "content": f"{marker}\n{turns[0]['content']}"}
        return turns
    return [{"role": "user", "content": marker}, *turns]


def run_longmemeval(proxy: Proxy, run: Run, profile: str, item: dict[str, Any], run_id: str,
                    reasoning: dict[str, Any]) -> None:
    conversation_id = f"lme-{run_id}-{item['question_id']}"
    messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a helpful assistant."}]
    pending: list[dict[str, Any]] = []

    def ingest() -> None:
        messages.extend([*pending, {"role": "user", "content": INGEST_REQUEST}])
        pending.clear()
        reply, _ = proxy.chat(profile, messages, conversation_id=conversation_id,
                              max_tokens=16, reasoning_effort="none")
        messages.append({"role": "assistant", "content": reply.content})
        # Feeding history in faster than compaction keeps up would overflow the main model.
        proxy.wait_for_background()

    sessions = list(zip(item["haystack_sessions"], item["haystack_dates"]))
    for number, (session, date) in enumerate(sessions, start=1):
        pending += session_messages(session, date)
        if sum(len(m["content"]) for m in pending) >= INGEST_CHARS or number == len(sessions):
            ingest()
            print(f"  longmemeval {item['question_id']}: {number}/{len(sessions)} sessions in")

    question = f"[Today is {item['question_date']}.] {item['question']}"
    reply, _ = proxy.chat(profile, [*messages, {"role": "user", "content": question}],
                          conversation_id=conversation_id, **reasoning)
    run.turns[profile].append(reply)
    expected = str(item["answer"])
    kind = item["question_type"]
    run.answers.append(
        Answer(profile, item["question_id"], kind, item["question"], expected, reply,
               compactions=len(proxy.snapshots(conversation_id)),
               judge_prompt=LONGMEMEVAL_JUDGES[kind].format(item["question"], expected, reply.content))
    )
    print(f"    asked ({kind}): {item['question']}")


# --- 3. Judging -------------------------------------------------------------------------

# The judge prompts of LongMemEval's evaluate_qa.py (github.com/xiaowu0162/LongMemEval, MIT
# licence), verbatim. Planted facts use the default and knowledge-update ones.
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
LONGMEMEVAL_JUDGES = {
    "single-session-user": JUDGE_DEFAULT,
    "single-session-assistant": JUDGE_DEFAULT,
    "multi-session": JUDGE_DEFAULT,
    "temporal-reasoning": JUDGE_TEMPORAL,
    "knowledge-update": JUDGE_KNOWLEDGE_UPDATE,
    "single-session-preference": JUDGE_PREFERENCE,
}


def judge(client: httpx.Client, engine: str, answers: list[Answer]) -> None:
    """The main model, thinking off, answers each judge prompt yes or no (as LongMemEval does:
    temperature 0, 10 tokens, 'yes' anywhere in the reply)."""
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


def recall(answers: list[Answer]) -> str:
    judged = [a for a in answers if a.correct is not None]
    if not judged:
        return "-"
    right = sum(a.correct is True for a in judged)
    return f"{right}/{len(judged)} ({right / len(judged):.0%})"


def compaction_bucket(answer: Answer) -> str:
    if answer.compactions is None:
        return "not compacted (passthrough)"
    if answer.compactions == 0:
        return "still in view"
    return "1 compaction" if answer.compactions == 1 else "2+ compactions"


def grouped(answers: list[Answer], key: Callable[[Answer], str]) -> dict[str, list[Answer]]:
    groups: dict[str, list[Answer]] = defaultdict(list)
    for answer in answers:
        groups[key(answer)].append(answer)
    return dict(sorted(groups.items()))


def table(title: str, answers: list[Answer], key: Callable[[Answer], str], profiles: list[str]) -> list[str]:
    groups = grouped(answers, key)
    out = [f"### {title}", "", "| | " + " | ".join(profiles) + " |", "|---|" + "---|" * len(profiles)]
    for name, group in groups.items():
        out.append(f"| {name} | " + " | ".join(recall([a for a in group if a.profile == p]) for p in profiles) + " |")
    return [*out, ""]


def render(config_path: Path, run: Run, args: argparse.Namespace) -> str:
    profiles = sorted({a.profile for a in run.answers})
    names = {c.name for c in PLANTED}
    planted = [a for a in run.answers if a.source in names]
    longmemeval = [a for a in run.answers if a.source not in names]
    out = [
        f"# Recall eval {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Config: `{config_path}`. Filler: {args.filler_tokens} tokens per paste. Reasoning effort: "
        f"{args.reasoning_effort or 'each profile default'}. LongMemEval questions: {args.longmemeval}.",
        "",
        "## Per profile",
        "",
        "| Profile | Planted facts | LongMemEval | TTFT median (s) | Cache hit, turns 2+ |",
        "|---|---|---|---|---|",
    ]
    for profile in profiles:
        replies = run.turns[profile]
        ttfts = [r.ttft_s for r in replies if r.ttft_s is not None]
        hits = [h for r in replies[1:] if (h := r.cache_hit) is not None]
        out.append(
            f"| {profile} | {recall([a for a in planted if a.profile == profile])} | "
            f"{recall([a for a in longmemeval if a.profile == profile])} | "
            f"{statistics.median(ttfts) if ttfts else 0:.2f} | {percent(mean_or_none(hits, 2))} |"
        )
    out += [""]
    if planted:
        out += ["## Planted facts", ""]
        out += table("By fact type", planted, lambda a: a.kind, profiles)
        out += table("By compactions the fact went through", planted, compaction_bucket, profiles)
    if longmemeval:
        out += ["## LongMemEval", ""]
        out += table("By question type", longmemeval, lambda a: a.kind, profiles)
    misses = [a for a in run.answers if a.correct is False]
    out += ["## Misses", ""]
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.recall")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    parser.add_argument("--profiles", help="comma-separated profiles for the planted facts (default: all)")
    parser.add_argument("--reasoning-effort", help="sent with every turn and question (default: each profile's own)")
    parser.add_argument("--filler-tokens", type=int, default=3000, help="size of each filler paste")
    parser.add_argument("--longmemeval", type=int, default=6, help="LongMemEval questions to run (0 to skip)")
    parser.add_argument("--longmemeval-profile", default="qwen3.8-managed")
    parser.add_argument("--skip-planted", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}"
    reasoning = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    run = Run()
    with httpx.Client(timeout=1800) as client:
        proxy = Proxy(client, f"http://{config.proxy.host}:{config.proxy.port}")
        available = [m["id"] for m in client.get(f"{proxy.url}/v1/models").json()["data"]]
        profiles = args.profiles.split(",") if args.profiles else available
        if not args.skip_planted:
            for profile in profiles:
                for conversation in PLANTED:
                    run_planted(proxy, run, profile, conversation, run_id, args.filler_tokens, reasoning)
        if args.longmemeval:
            if not LONGMEMEVAL_PATH.exists():
                raise SystemExit(f"{LONGMEMEVAL_PATH} is missing; see the README for the download.")
            for item in longmemeval_subset(LONGMEMEVAL_PATH, args.longmemeval):
                run_longmemeval(proxy, run, args.longmemeval_profile, item, run_id, reasoning)
        print(f"judging {len(run.answers)} answers")
        judge(client, config.upstreams["main"].url, run.answers)

    report_dir = Path("evals/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"recall-{run_id}.md"
    path.write_text(render(args.config, run, args), encoding="utf-8")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
