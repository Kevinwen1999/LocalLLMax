"""Runtime eval: measure the live system on real hardware and check what the design assumes.

    python -m evals.runtime [--config localllmax.toml]

Needs `python -m localllmax up` running. It:

1. replays scripted coding and research conversations through the proxy under every
   profile, recording time to first token, cache-hit percentage and governor interventions
   per turn, and flagging turns that reprocess more than their new message;
2. checks llama-server behaviour the design relies on but research could not confirm, each
   with a pass/fail verdict: priming with `n_predict: 0`, whether the stop-thinking call and
   the reasoning budget write the budget message into the reasoning, and the size of a
   context checkpoint as llama-server logs it;
3. measures decode speed on long generations and checks every reply, conversation turns
   included, for the known garbage pattern. To compare MTP on and off, run it once with each
   `mtp` setting in `[upstream.main.launch]` (restarting `up` in between); the report records
   which one was configured.

It writes a Markdown report to evals/reports/.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from evals.conversations import CONVERSATIONS, ScriptedConversation
from localllmax.config import Config, load_config
from localllmax.governor import BUDGET_REACHED_LOG, LOOP_ENDED_LOG
from localllmax.lookup import is_empty_answer

# A later turn should process only its new message plus the chat template's turn markers;
# more than this many extra tokens means part of the history was reprocessed.
REPROCESS_MARGIN_TOKENS = 64
# The known MTP failure on CUDA/Windows: long runs of slashes, or of one character. Whitespace
# and the characters of markdown rules, tables and banners repeat legitimately.
GARBAGE_PATTERN = re.compile(r"/{16,}|([^\s=\-#*_~.|+])\1{40,}")
# A marker message, so the checks can tell where the engine inserted it.
BUDGET_MARKER = "BUDGET-MARKER: wrap up and answer now."
HARD_PROMPT = (
    "How many positive integers below 10,000 are divisible by 3 or 7 but not by 21, and whose "
    "digits sum to an even number? Reason it through carefully before answering."
)
# The stop-thinking call should end thinking within a few dozen characters.
STOP_WITHIN_CHARS = 400
# 32 checkpoints per slot at this size stay under 8 GiB, beside the 24 GiB prompt cache.
CHECKPOINT_BUDGET_MIB = 256

INTERVENTIONS = {LOOP_ENDED_LOG: "loop ended", BUDGET_REACHED_LOG: "budget reached"}


def utf8_console() -> None:
    """Print in UTF-8: model output and reports carry characters (⚠, →) that a Windows
    console's code page (cp1252) can't encode, which would end a run of hours."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


@dataclass
class Reply:
    completion_id: str | None = None
    content: str = ""
    reasoning: str = ""
    ttft_s: float | None = None
    total_s: float = 0.0
    timings: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None

    @property
    def is_empty_answer(self) -> bool:
        """The model thought, then ended of its own accord with no text (the evals send no tools,
        so a reply has no tool calls), by the proxy's own rule."""
        return is_empty_answer({"content": self.content, "reasoning_content": self.reasoning}, self.finish_reason)

    @property
    def cached_tokens(self) -> int | None:
        return self.timings.get("cache_n")

    @property
    def processed_tokens(self) -> int | None:
        return self.timings.get("prompt_n")

    @property
    def cache_hit(self) -> float | None:
        cached, processed = self.cached_tokens, self.processed_tokens
        if cached is None or processed is None or cached + processed == 0:
            return None
        return float(cached) / float(cached + processed)


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def mean_or_none(values: list[float], digits: int = 1) -> float | None:
    return round(statistics.mean(values), digits) if values else None


class LogTail:
    """The part of a log file written since this object was created, so each run reads only its own lines."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._start = path.stat().st_size if path.exists() else 0
        self._new_from = self._start

    def read(self) -> str:
        if not self.path.exists():
            return ""
        with self.path.open("rb") as f:
            f.seek(self._start)
            return f.read().decode("utf-8", errors="replace")

    def read_new(self) -> str:
        """The whole lines written since the last `read_new` (or since this object was created);
        a line still being written waits for the next call."""
        if not self.path.exists():
            return ""
        with self.path.open("rb") as f:
            f.seek(self._new_from)
            written = f.read()
        whole = written[: written.rfind(b"\n") + 1]
        self._new_from += len(whole)
        return whole.decode("utf-8", errors="replace")


def stream_events(client: httpx.Client, url: str, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
    with client.stream("POST", url, json=body) as r:
        r.raise_for_status()
        yield from sse_events(r)


def sse_events(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """The decoded events of a streamed Chat Completions response."""
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            yield json.loads(line[len("data: "):])


def read_reply(events: Iterator[dict[str, Any]], started: float, reply: Reply | None = None) -> Reply:
    """Accumulate streamed Chat Completions events into a reply (or into `reply`, event by event)."""
    reply = reply or Reply()
    for event in events:
        reply.completion_id = reply.completion_id or event.get("id")
        if isinstance(event.get("timings"), dict):
            reply.timings = event["timings"]
        choices = event.get("choices") or []
        delta = choices[0].get("delta", {}) if choices else {}
        if choices and choices[0].get("finish_reason"):
            reply.finish_reason = choices[0]["finish_reason"]
        if (delta.get("content") or delta.get("reasoning_content")) and reply.ttft_s is None:
            reply.ttft_s = time.perf_counter() - started
        reply.content += delta.get("content") or ""
        reply.reasoning += delta.get("reasoning_content") or ""
    reply.total_s = time.perf_counter() - started
    return reply


def find_garbage(text: str) -> str | None:
    """An excerpt around the first garbage run, with enough context to spot a false positive."""
    match = GARBAGE_PATTERN.search(text)
    if match is None:
        return None
    return text[max(0, match.start() - 80) : match.end() + 80]


def count_tokens(client: httpx.Client, engine: str, text: str) -> int:
    return len(client.post(f"{engine}/tokenize", json={"content": text}).json()["tokens"])


# --- 1. Conversations through the proxy -------------------------------------------------


@dataclass
class TurnResult:
    profile: str
    conversation: str
    turn: int
    reply: Reply
    # Tokens in this turn's new user message, on its own.
    new_message_tokens: int
    garbage: str | None = None
    interventions: list[str] = field(default_factory=list)

    @property
    def reprocessed(self) -> bool:
        """Did this turn process more than its new message, i.e. miss cache on part of the history?"""
        processed = self.reply.processed_tokens
        return (
            self.turn > 1
            and processed is not None
            and processed > self.new_message_tokens + REPROCESS_MARGIN_TOKENS
        )


def run_conversation(
    client: httpx.Client,
    proxy: str,
    engine: str,
    profile: str,
    conversation: ScriptedConversation,
    reasoning_effort: str,
) -> list[TurnResult]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": conversation.system}]
    results = []
    for turn, text in enumerate(conversation.user_turns, start=1):
        messages.append({"role": "user", "content": text})
        body = {
            "model": profile,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": reasoning_effort,
        }
        started = time.perf_counter()
        reply = read_reply(stream_events(client, f"{proxy}/v1/chat/completions", body), started)
        messages.append({"role": "assistant", "content": reply.content, "reasoning_content": reply.reasoning})
        result = TurnResult(
            profile,
            conversation.name,
            turn,
            reply,
            new_message_tokens=count_tokens(client, engine, text),
            garbage=find_garbage(reply.reasoning + "\n" + reply.content),
        )
        results.append(result)
        print(
            f"  {profile} {conversation.name} turn {turn}: ttft={reply.ttft_s or 0:.2f}s "
            f"cache_hit={percent(reply.cache_hit)} reasoning_chars={len(reply.reasoning)}"
            f"{' REPROCESSED' if result.reprocessed else ''}{' GARBAGE' if result.garbage else ''}"
        )
    return results


def attach_interventions(results: list[TurnResult], proxy_log: str) -> None:
    lines = proxy_log.splitlines()
    for result in results:
        completion = result.reply.completion_id
        if not completion:
            continue
        for line in lines:
            if f"completion={completion}" in line:
                result.interventions += [name for words, name in INTERVENTIONS.items() if words in line]


# --- 2. llama-server verification checks ------------------------------------------------


def check_priming(client: httpx.Client, engine: str) -> dict[str, Any]:
    """Does `n_predict: 0` evaluate the prompt into the cache without generating anything?"""
    system = "You are a terse assistant. Background facts: " + " ".join(
        f"Item {i} costs {i * 3} credits." for i in range(150)
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "What does item 42 cost?"}]
    no_thinking = {"chat_template_kwargs": {"enable_thinking": False}}
    primed = client.post(
        f"{engine}/v1/chat/completions", json={"messages": messages, "n_predict": 0, **no_thinking}
    ).json()
    primed_message = (primed.get("choices") or [{}])[0].get("message", {})
    follow = client.post(
        f"{engine}/v1/chat/completions", json={"messages": messages, "n_predict": 8, **no_thinking}
    ).json()
    follow_timings = follow.get("timings", {})
    reused = (follow_timings.get("cache_n") or 0) > 0 and (follow_timings.get("prompt_n") or 0) < 20
    return {
        "pass": reused,
        "criterion": "the follow-up request finds the primed prompt in cache (fewer than 20 tokens processed)",
        "primed_completion_tokens": primed.get("usage", {}).get("completion_tokens"),
        "primed_content": primed_message.get("content"),
        "primed_prompt_n": primed.get("timings", {}).get("prompt_n"),
        "follow_cache_n": follow_timings.get("cache_n"),
        "follow_prompt_n": follow_timings.get("prompt_n"),
        "stray_token": bool(primed.get("usage", {}).get("completion_tokens")) or bool(primed_message.get("content")),
    }


def thinking_request(budget_tokens: int, max_tokens: int, **extra: Any) -> dict[str, Any]:
    """A streamed request that makes the model think at length, with the marker as budget message."""
    return {
        "messages": [{"role": "user", "content": HARD_PROMPT}],
        "stream": True,
        "reasoning_budget_tokens": budget_tokens,
        "reasoning_budget_message": f"\n\n{BUDGET_MARKER}\n",
        "max_tokens": max_tokens,
        **extra,
    }


def check_stop_thinking(client: httpx.Client, engine: str) -> dict[str, Any]:
    """Does the live `reasoning_end` control call stop thinking, and does it write the budget
    message into the reasoning (which would look like 'budget reached' to the governor)?"""
    started = time.perf_counter()
    reply = Reply()
    control: dict[str, Any] = {}
    chars_before = 0
    for event in stream_events(
        client, f"{engine}/v1/chat/completions", thinking_request(8192, 9000, reasoning_control=True)
    ):
        read_reply(iter([event]), started, reply)
        if not control and len(reply.reasoning) > 400:
            chars_before = len(reply.reasoning)
            r = client.post(
                f"{engine}/v1/chat/completions/control", json={"id": reply.completion_id, "action": "reasoning_end"}
            )
            control = {"status": r.status_code, "body": r.text[:200]}
    after = reply.reasoning[chars_before:]
    return {
        "pass": control.get("status") == 200 and len(after) < STOP_WITHIN_CHARS,
        "criterion": f"the control call returns 200 and thinking ends within {STOP_WITHIN_CHARS} characters",
        "control_response": control,
        "reasoning_chars_before_control": chars_before,
        "reasoning_chars_after_control": len(after),
        "marker_in_reasoning_after_control": BUDGET_MARKER in after,
        "answer_chars": len(reply.content),
    }


def check_budget_message(client: httpx.Client, engine: str) -> dict[str, Any]:
    """When the reasoning budget runs out, does the forced message appear in `reasoning_content`?"""
    reply = read_reply(
        stream_events(client, f"{engine}/v1/chat/completions", thinking_request(64, 600)), time.perf_counter()
    )
    in_reasoning, in_content = BUDGET_MARKER in reply.reasoning, BUDGET_MARKER in reply.content
    return {
        "pass": in_reasoning and not in_content,
        "criterion": "the budget message is in reasoning_content and not in content",
        "marker_in_reasoning": in_reasoning,
        "marker_in_content": in_content,
        "reasoning_chars": len(reply.reasoning),
        "answer_chars": len(reply.content),
    }


def check_checkpoints(main_log: str) -> dict[str, Any]:
    """How big is a context checkpoint, as llama-server logs it, and did any request fall back
    to reprocessing its whole prompt during this run?"""
    sizes = [float(m) for m in re.findall(r"checkpoint[^\n]*?size\s*=\s*([\d.]+)\s*MiB", main_log)]
    return {
        "pass": bool(sizes) and max(sizes) <= CHECKPOINT_BUDGET_MIB,
        "criterion": f"checkpoints are logged and none is over {CHECKPOINT_BUDGET_MIB} MiB",
        "checkpoints_logged": len(sizes),
        "size_mib_min": min(sizes) if sizes else None,
        "size_mib_max": max(sizes) if sizes else None,
        "size_mib_mean": mean_or_none(sizes),
        "full_reprocess_lines_this_run": main_log.count("forcing full prompt re-processing"),
    }


# --- 3. Decode speed and garbage --------------------------------------------------------


def check_long_generation(client: httpx.Client, proxy: str, profile: str, runs: int) -> dict[str, Any]:
    speeds, acceptance = [], []
    garbage: list[dict[str, Any]] = []
    for i in range(runs):
        body = {
            "model": profile,
            "messages": [{"role": "user", "content": f"Write a long, detailed tutorial (part {i + 1}) on building a "
                          "REST API in Python with FastAPI, with many code examples."}],
            "reasoning_effort": "none",
            "max_tokens": 2048,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        reply = read_reply(stream_events(client, f"{proxy}/v1/chat/completions", body), time.perf_counter())
        timings = reply.timings
        if timings.get("predicted_per_second"):
            speeds.append(float(timings["predicted_per_second"]))
        if timings.get("draft_n"):
            acceptance.append(timings.get("draft_n_accepted", 0) / timings["draft_n"])
        if excerpt := find_garbage(reply.content):
            garbage.append({"run": i + 1, "excerpt": excerpt})
        print(f"  long generation {i + 1}/{runs}: {timings.get('predicted_per_second', 0):.1f} tok/s")
    return {
        "runs": runs,
        "mtp_active": bool(acceptance),
        "decode_tok_s_mean": mean_or_none(speeds),
        "draft_acceptance_mean": mean_or_none(acceptance, digits=2),
        "runs_with_garbage": garbage,
    }


# --- Report -----------------------------------------------------------------------------


def render(
    config_path: Path,
    mtp_configured: bool | None,
    turns: list[TurnResult],
    checks: dict[str, dict[str, Any]],
    long_gen: dict[str, Any],
) -> str:
    mtp = "unknown" if mtp_configured is None else ("on" if mtp_configured else "off")
    out = [f"# Runtime eval {datetime.now():%Y-%m-%d %H:%M}", "", f"Config: `{config_path}` (MTP configured {mtp})", ""]
    if turns:
        out += render_turns(turns)
    for name, result in checks.items():
        verdict = "PASS" if result["pass"] else "FAIL"
        out += [f"### {name}: {verdict}", "", "```json", json.dumps(result, indent=2), "```", ""]
    out += ["## Long generations", "", "```json", json.dumps(long_gen, indent=2), "```", ""]
    return "\n".join(out)


def render_turns(turns: list[TurnResult]) -> list[str]:
    out = [
        "## Per profile",
        "",
        "| Profile | Turns | TTFT median (s) | Cache hit, turns 2+ | Loops ended | Budget reached | Reprocessed turns | Garbage |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for profile in sorted({turn.profile for turn in turns}):
        ours = [turn for turn in turns if turn.profile == profile]
        ttfts = [turn.reply.ttft_s for turn in ours if turn.reply.ttft_s is not None]
        hits = [hit for turn in ours if turn.turn > 1 and (hit := turn.reply.cache_hit) is not None]
        loops = sum("loop ended" in turn.interventions for turn in ours)
        budgets = sum("budget reached" in turn.interventions for turn in ours)
        reprocessed = [f"{turn.conversation}#{turn.turn}" for turn in ours if turn.reprocessed]
        garbage = [f"{turn.conversation}#{turn.turn}" for turn in ours if turn.garbage]
        out.append(
            f"| {profile} | {len(ours)} | {statistics.median(ttfts):.2f} | {percent(mean_or_none(hits, 2))} | "
            f"{loops}/{len(ours)} | {budgets}/{len(ours)} | {', '.join(reprocessed) or 'none'} | "
            f"{', '.join(garbage) or 'none'} |"
        )
    out += [
        "",
        "## Turns",
        "",
        "| Profile | Conversation | Turn | TTFT (s) | New message tokens | Cached | Processed | Hit | Reasoning chars | Interventions |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for turn in turns:
        reply = turn.reply
        out.append(
            f"| {turn.profile} | {turn.conversation} | {turn.turn} | {reply.ttft_s or 0:.2f} | {turn.new_message_tokens} | "
            f"{reply.cached_tokens} | {reply.processed_tokens} | {percent(reply.cache_hit)}{' ⚠' if turn.reprocessed else ''} | "
            f"{len(reply.reasoning)} | {', '.join(turn.interventions) or '-'} |"
        )
    garbled = [turn for turn in turns if turn.garbage]
    if garbled:
        out += ["", "## Garbage in conversation turns", ""]
        out += [f"- {turn.profile} {turn.conversation}#{turn.turn}: `{turn.garbage!r}`" for turn in garbled]
    out += ["", "## Verification checks", ""]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.runtime")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    parser.add_argument(
        "--reasoning-effort", default="low", help="the reasoning_effort sent with each scripted turn"
    )
    parser.add_argument("--long-runs", type=int, default=3, help="long generations for speed and garbage checks")
    parser.add_argument(
        "--only-long", action="store_true", help="run only the long generations (speed and garbage check)"
    )
    args = parser.parse_args()
    utf8_console()

    config: Config = load_config(args.config)
    proxy = f"http://{config.proxy.host}:{config.proxy.port}"
    main_upstream = config.upstreams["main"]
    engine = main_upstream.url
    proxy_log, main_log = LogTail(config.log_file("proxy")), LogTail(config.log_file("main"))

    with httpx.Client(timeout=900) as client:
        profiles = [m["id"] for m in client.get(f"{proxy}/v1/models").json()["data"]]
        print(f"profiles: {', '.join(profiles)}")
        turns: list[TurnResult] = []
        checks: dict[str, dict[str, Any]] = {}
        if not args.only_long:
            for profile in profiles:
                for conversation in CONVERSATIONS:
                    turns += run_conversation(client, proxy, engine, profile, conversation, args.reasoning_effort)
            print("verification checks")
            checks = {
                "Priming with n_predict 0": check_priming(client, engine),
                "Stop-thinking control call": check_stop_thinking(client, engine),
                "Budget message in reasoning": check_budget_message(client, engine),
            }
        print("long generations")
        long_gen = check_long_generation(client, proxy, profiles[0], args.long_runs)

    time.sleep(1)  # let the proxy flush its log
    attach_interventions(turns, proxy_log.read())
    if not args.only_long:
        checks["Context checkpoints (main.log)"] = check_checkpoints(main_log.read())

    report_dir = Path("evals/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"runtime-{datetime.now():%Y%m%d-%H%M%S}.md"
    mtp_configured = main_upstream.launch.mtp if main_upstream.launch else None
    path.write_text(render(args.config, mtp_configured, turns, checks, long_gen), encoding="utf-8")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
