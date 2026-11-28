"""Runtime eval: measure the live system on real hardware and check what the design assumes.

    python -m evals.runtime [--config localllmax.toml]

Needs `python -m localllmax up` running. It:

1. replays scripted coding and research conversations through the proxy under every
   profile, recording time to first token, cache-hit percentage and governor interventions
   per turn, and flagging turns whose cache hit drops unexpectedly;
2. checks llama-server behaviour the design relies on but research could not confirm:
   priming with `n_predict: 0`, whether the stop-thinking call and the reasoning budget
   write the budget message into the reasoning, and how much host RAM a context
   checkpoint takes;
3. measures decode speed on long generations (run it once with `mtp = false` and once
   with `mtp = true` to compare) and checks the output for the known garbage pattern.

It writes a Markdown report to evals/reports/.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from evals.conversations import CONVERSATIONS, ScriptedConversation
from localllmax.config import Config, load_config

# A later turn's prompt extends the previous one, so most of it should come from cache.
EXPECTED_CACHE_HIT = 0.5
# The known MTP failure on CUDA/Windows: long runs of slashes in the output.
GARBAGE = re.compile(r"/{16,}|(.)\1{40,}")
MARKER = "BUDGET-MARKER: wrap up and answer now."
HARD_PROMPT = (
    "How many positive integers below 10,000 are divisible by 3 or 7 but not by 21, and whose "
    "digits sum to an even number? Reason it through carefully before answering."
)


@dataclass
class Reply:
    completion_id: str | None = None
    content: str = ""
    reasoning: str = ""
    ttft_s: float | None = None
    total_s: float = 0.0
    timings: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def cache_hit(self) -> float | None:
        cached, processed = self.timings.get("cache_n"), self.timings.get("prompt_n")
        if cached is None or processed is None or cached + processed == 0:
            return None
        return float(cached) / float(cached + processed)


def stream_events(client: httpx.Client, url: str, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
    with client.stream("POST", url, json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                yield json.loads(line[len("data: "):])


def collect(events: Iterator[dict[str, Any]], started: float, reply: Reply | None = None) -> Reply:
    reply = reply or Reply()
    for event in events:
        reply.completion_id = reply.completion_id or event.get("id")
        if isinstance(event.get("timings"), dict):
            reply.timings = event["timings"]
        if isinstance(event.get("usage"), dict):
            reply.usage = event["usage"]
        choices = event.get("choices") or []
        delta = choices[0].get("delta", {}) if choices else {}
        text = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
        if text and reply.ttft_s is None:
            reply.ttft_s = time.perf_counter() - started
        reply.content += delta.get("content") or ""
        reply.reasoning += delta.get("reasoning_content") or ""
    reply.total_s = time.perf_counter() - started
    return reply


# --- 1. Conversations through the proxy -------------------------------------------------


@dataclass
class TurnResult:
    profile: str
    conversation: str
    turn: int
    reply: Reply
    interventions: list[str] = field(default_factory=list)

    @property
    def cache_flag(self) -> bool:
        hit = self.reply.cache_hit
        return self.turn > 1 and hit is not None and hit < EXPECTED_CACHE_HIT


def run_conversation(
    client: httpx.Client, proxy: str, profile: str, convo: ScriptedConversation, reasoning_effort: str
) -> list[TurnResult]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": convo.system}]
    results = []
    for turn, text in enumerate(convo.user_turns, start=1):
        messages.append({"role": "user", "content": text})
        body = {
            "model": profile,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": reasoning_effort,
        }
        started = time.perf_counter()
        reply = collect(stream_events(client, f"{proxy}/v1/chat/completions", body), started)
        messages.append({"role": "assistant", "content": reply.content, "reasoning_content": reply.reasoning})
        results.append(TurnResult(profile, convo.name, turn, reply))
        hit = reply.cache_hit
        print(
            f"  {profile} {convo.name} turn {turn}: ttft={reply.ttft_s or 0:.2f}s "
            f"cache_hit={'-' if hit is None else f'{hit:.0%}'} reasoning_chars={len(reply.reasoning)}"
        )
    return results


def attach_interventions(results: list[TurnResult], proxy_log: Path) -> None:
    lines = proxy_log.read_text(encoding="utf-8", errors="replace").splitlines() if proxy_log.exists() else []
    for result in results:
        cid = result.reply.completion_id
        for line in lines:
            if cid and f"completion={cid}" in line:
                if "thinking loop detected" in line:
                    result.interventions.append("loop")
                elif "thinking budget reached" in line:
                    result.interventions.append("budget")


# --- 2. llama-server verification checks ------------------------------------------------


def check_priming(client: httpx.Client, engine: str) -> dict[str, Any]:
    """Does `n_predict: 0` evaluate the prompt into the cache without generating anything?"""
    system = "You are a terse assistant. " + "Background facts: " + " ".join(
        f"Item {i} costs {i * 3} credits." for i in range(150)
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "What does item 42 cost?"}]
    primed = client.post(
        f"{engine}/v1/chat/completions",
        json={"messages": messages, "max_tokens": 0, "chat_template_kwargs": {"enable_thinking": False}},
    ).json()
    message = (primed.get("choices") or [{}])[0].get("message", {})
    follow = client.post(
        f"{engine}/v1/chat/completions",
        json={"messages": messages, "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}},
    ).json()
    t = follow.get("timings", {})
    return {
        "primed_completion_tokens": primed.get("usage", {}).get("completion_tokens"),
        "primed_content": message.get("content"),
        "primed_prompt_n": primed.get("timings", {}).get("prompt_n"),
        "follow_cache_n": t.get("cache_n"),
        "follow_prompt_n": t.get("prompt_n"),
        "stray_token": bool(primed.get("usage", {}).get("completion_tokens")) or bool(message.get("content")),
        "priming_reused": (t.get("cache_n") or 0) > 0 and (t.get("prompt_n") or 0) < 20,
    }


def check_stop_thinking(client: httpx.Client, engine: str) -> dict[str, Any]:
    """Does the live `reasoning_end` control call stop thinking, and does it write the budget
    message into the reasoning (which would look like 'budget reached' to the governor)?"""
    body = {
        "messages": [{"role": "user", "content": HARD_PROMPT}],
        "stream": True,
        "reasoning_control": True,
        "reasoning_budget_tokens": 8192,
        "reasoning_budget_message": f"\n\n{MARKER}\n",
        "max_tokens": 9000,
    }
    started = time.perf_counter()
    reply = Reply()
    control: dict[str, Any] = {}
    before_chars = 0
    events = stream_events(client, f"{engine}/v1/chat/completions", body)
    for event in events:
        collect(iter([event]), started, reply)
        if not control and len(reply.reasoning) > 400:
            before_chars = len(reply.reasoning)
            r = client.post(
                f"{engine}/v1/chat/completions/control", json={"id": reply.completion_id, "action": "reasoning_end"}
            )
            control = {"status": r.status_code, "body": r.text[:200]}
    after = reply.reasoning[before_chars:]
    return {
        "control_response": control,
        "reasoning_chars_before_control": before_chars,
        "reasoning_chars_after_control": len(after),
        "marker_in_reasoning_after_control": MARKER in after,
        "answer_chars": len(reply.content),
    }


def check_budget_message(client: httpx.Client, engine: str) -> dict[str, Any]:
    """When the reasoning budget runs out, does the forced message appear in `reasoning_content`?"""
    body = {
        "messages": [{"role": "user", "content": HARD_PROMPT}],
        "stream": True,
        "reasoning_budget_tokens": 64,
        "reasoning_budget_message": f"\n\n{MARKER}\n",
        "max_tokens": 600,
    }
    reply = collect(stream_events(client, f"{engine}/v1/chat/completions", body), time.perf_counter())
    return {
        "marker_in_reasoning": MARKER in reply.reasoning,
        "marker_in_content": MARKER in reply.content,
        "reasoning_chars": len(reply.reasoning),
        "answer_chars": len(reply.content),
    }


def checkpoint_sizes(main_log: Path) -> dict[str, Any]:
    text = main_log.read_text(encoding="utf-8", errors="replace") if main_log.exists() else ""
    sizes = [float(m) for m in re.findall(r"checkpoint[^\n]*?size\s*=\s*([\d.]+)\s*MiB", text)]
    return {
        "checkpoints_logged": len(sizes),
        "size_mib_min": min(sizes) if sizes else None,
        "size_mib_max": max(sizes) if sizes else None,
        "size_mib_mean": round(statistics.mean(sizes), 1) if sizes else None,
        "full_reprocess_lines": text.count("forcing full prompt re-processing"),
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
        reply = collect(stream_events(client, f"{proxy}/v1/chat/completions", body), time.perf_counter())
        t = reply.timings
        if t.get("predicted_per_second"):
            speeds.append(float(t["predicted_per_second"]))
        if t.get("draft_n"):
            acceptance.append(t.get("draft_n_accepted", 0) / t["draft_n"])
        if match := GARBAGE.search(reply.content):
            # Keep the surroundings, so a false positive (a long markdown rule, say) is easy to tell apart.
            start, end = max(0, match.start() - 80), min(len(reply.content), match.end() + 80)
            garbage.append({"run": i + 1, "match": match.group(0)[:60], "excerpt": reply.content[start:end]})
        print(f"  long generation {i + 1}/{runs}: {t.get('predicted_per_second', 0):.1f} tok/s")
    return {
        "mtp_active": bool(acceptance),
        "decode_tok_s_mean": round(statistics.mean(speeds), 1) if speeds else None,
        "draft_acceptance_mean": round(statistics.mean(acceptance), 2) if acceptance else None,
        "runs_with_garbage": garbage,
    }


# --- Report -----------------------------------------------------------------------------


def render(
    config_path: Path,
    turns: list[TurnResult],
    checks: dict[str, dict[str, Any]],
    long_gen: dict[str, Any],
) -> str:
    out = [f"# Runtime eval {datetime.now():%Y-%m-%d %H:%M}", "", f"Config: `{config_path}`", ""]
    if not turns:
        out += ["## Long generations", "", "```json", json.dumps(long_gen, indent=2), "```", ""]
        return "\n".join(out)
    out += ["## Per profile", "", "| Profile | Turns | TTFT median (s) | Cache hit, turns 2+ | Loop rate | Budget reached | Flagged turns |",
            "|---|---|---|---|---|---|---|"]
    for profile in sorted({t.profile for t in turns}):
        ts = [t for t in turns if t.profile == profile]
        ttfts = [t.reply.ttft_s for t in ts if t.reply.ttft_s is not None]
        hits = [h for t in ts if t.turn > 1 and (h := t.reply.cache_hit) is not None]
        loops = sum("loop" in t.interventions for t in ts)
        budgets = sum("budget" in t.interventions for t in ts)
        flagged = [f"{t.conversation}#{t.turn}" for t in ts if t.cache_flag]
        out.append(
            f"| {profile} | {len(ts)} | {statistics.median(ttfts):.2f} | "
            f"{statistics.mean(hits):.0%} | {loops}/{len(ts)} | {budgets}/{len(ts)} | {', '.join(flagged) or 'none'} |"
        )
    out += ["", "## Turns", "", "| Profile | Conversation | Turn | TTFT (s) | Cached | Processed | Hit | Reasoning chars | Interventions |",
            "|---|---|---|---|---|---|---|---|---|"]
    for t in turns:
        hit = t.reply.cache_hit
        out.append(
            f"| {t.profile} | {t.conversation} | {t.turn} | {t.reply.ttft_s or 0:.2f} | {t.reply.timings.get('cache_n')} | "
            f"{t.reply.timings.get('prompt_n')} | {'-' if hit is None else f'{hit:.0%}'}{' ⚠' if t.cache_flag else ''} | "
            f"{len(t.reply.reasoning)} | {', '.join(t.interventions) or '-'} |"
        )
    out += ["", "## Verification checks", ""]
    for name, result in checks.items():
        out += [f"### {name}", "", "```json", json.dumps(result, indent=2), "```", ""]
    out += ["## Long generations", "", "```json", json.dumps(long_gen, indent=2), "```", ""]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.runtime")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    parser.add_argument("--reasoning-effort", default="low", help="thinking level for the scripted conversations")
    parser.add_argument("--long-runs", type=int, default=3, help="long generations for speed and garbage checks")
    parser.add_argument(
        "--only-long", action="store_true", help="run only the long generations (speed and garbage check)"
    )
    args = parser.parse_args()

    config: Config = load_config(args.config)
    proxy = f"http://{config.proxy.host}:{config.proxy.port}"
    engine = config.upstreams["main"].url
    log_dir = config.engine.log_dir if config.engine else Path("logs")

    with httpx.Client(timeout=900) as client:
        profiles = [m["id"] for m in client.get(f"{proxy}/v1/models").json()["data"]]
        print(f"profiles: {', '.join(profiles)}")
        turns: list[TurnResult] = []
        checks: dict[str, dict[str, Any]] = {}
        if not args.only_long:
            for profile in profiles:
                for convo in CONVERSATIONS:
                    turns += run_conversation(client, proxy, profile, convo, args.reasoning_effort)
            print("verification checks")
            checks = {
                "Priming with n_predict 0": check_priming(client, engine),
                "Stop-thinking control call": check_stop_thinking(client, engine),
                "Budget message in reasoning": check_budget_message(client, engine),
            }
        print("long generations")
        long_gen = check_long_generation(client, proxy, profiles[0], args.long_runs)

    time.sleep(1)  # let the proxy flush its log
    attach_interventions(turns, log_dir / "proxy.log")
    if not args.only_long:
        checks["Context checkpoints (main.log)"] = checkpoint_sizes(log_dir / "main.log")

    report_dir = Path("evals/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"runtime-{datetime.now():%Y%m%d-%H%M%S}.md"
    path.write_text(render(args.config, turns, checks, long_gen), encoding="utf-8")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
