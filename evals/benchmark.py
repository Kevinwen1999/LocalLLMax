"""Benchmark eval: one fixed prompt, replayed a few times through the proxy, for answers to compare by hand.

    python -m evals.benchmark [--config localllmax.toml] [--prompt evals/prompts/hydropulse-launch.md]
                              [--profile qwen3.8-passthrough] [--effort medium] [--runs 4]

Needs `python -m localllmax up` running, with the same config (or run it at a past commit with
`python -m evals.at_commit <commit> benchmark`, for a commit that has this eval and its prompts,
from #63 on). Each run sends the prompt alone, as the first user message of a new conversation,
streamed, so the proxy ends the thinking at a line end as it does for a harness. The prompts in evals/prompts/ are fixed: change one and earlier reports no longer
compare.

The report in evals/reports/ gives, for each run, its time to first token, the size of its
thinking and answer, and whether the reasoning budget cut its thinking (at a line end, or by the
engine) or the loop detector ended it, from the proxy log. Then each run's whole thinking and
answer, to read: a budget message's effect on the answer is judged there, not counted.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx

from evals.recall import current_commit, logged_lines, logged_replies
from evals.runtime import LogTail, Reply, read_reply, stream_events, utf8_console
from localllmax.config import load_config
from localllmax.governor import BUDGET_REACHED_LOG, LOOP_ENDED_LOG

DEFAULT_PROMPT = Path("evals/prompts/hydropulse-launch.md")
DEFAULT_PROFILE = "qwen3.8-passthrough"
DEFAULT_EFFORT = "medium"
DEFAULT_RUNS = 4
REPORTS_DIR = Path("evals/reports")
# How the proxy logs where a budget cut came: see ThinkingWatcher.
CUT_WORDS = {"line_end": "at a line end", "engine": "by the engine"}


@dataclass(frozen=True)
class BenchmarkSettings:
    config: Path
    prompt: Path
    profile: str
    effort: str
    budget_message: str
    commit: str = "unknown"


def replay(client: httpx.Client, proxy: str, prompt: str, profile: str, effort: str) -> Reply:
    """One run: the prompt as the only message of a new conversation, streamed through the proxy."""
    body = {
        "model": profile,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": effort,
        "stream": True,
    }
    started = time.perf_counter()
    return read_reply(stream_events(client, f"{proxy}/v1/chat/completions", body), started)


def budget_cuts(proxy_log: str) -> dict[str, str]:
    """Each reply the reasoning budget cut, by completion id, and where the cut came."""
    cuts = {}
    for completion, line in logged_lines(proxy_log, BUDGET_REACHED_LOG, "completion=").items():
        cut = line.split(" cut=")[1].split()[0] if " cut=" in line else ""
        cuts[completion] = CUT_WORDS.get(cut, "yes")
    return cuts


def render(settings: BenchmarkSettings, runs: list[Reply], proxy_log: str) -> str:
    cuts = budget_cuts(proxy_log)
    loops = logged_replies(proxy_log, LOOP_ENDED_LOG, "completion=")
    out = [
        f"# Benchmark {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Prompt: `{settings.prompt.as_posix()}`, under `{settings.profile}` at `reasoning_effort` {settings.effort}.",
        "",
        f"Config: `{settings.config.as_posix()}`. Commit: `{settings.commit}`.",
        "",
        f'Budget message: `"{settings.budget_message}"`.',
        "",
        "## Runs",
        "",
        "Budget cut and loop ended are read from the proxy log, by each reply's completion id.",
        "",
        "| Run | TTFT (s) | Total (s) | Thinking (chars) | Answer (chars) | Budget cut | Loop ended |",
        "|---|---|---|---|---|---|---|",
    ]
    for number, run in enumerate(runs, 1):
        ttft = "-" if run.ttft_s is None else f"{run.ttft_s:.2f}"
        out.append(
            f"| {number} | {ttft} | {run.total_s:.0f} | {len(run.reasoning)} | {len(run.content)} | "
            f"{cuts.get(run.completion_id or '', 'no')} | {'yes' if run.completion_id in loops else 'no'} |"
        )
    for number, run in enumerate(runs, 1):
        out += [
            "",
            f"## Run {number}",
            "",
            "<details><summary>Thinking</summary>",
            "",
            "```text",
            run.reasoning,
            "```",
            "",
            "</details>",
            "",
            "### Answer",
            "",
            run.content,
        ]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.benchmark")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT, help="a fixed prompt from evals/prompts/")
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--effort", default=DEFAULT_EFFORT, help="reasoning_effort for every run")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    args = parser.parse_args()
    utf8_console()

    config = load_config(args.config)
    prompt = args.prompt.read_text(encoding="utf-8")
    proxy_log = LogTail(config.log_file("proxy"))
    proxy = f"http://{config.proxy.host}:{config.proxy.port}"
    runs = []
    with httpx.Client(timeout=1800) as client:
        for number in range(1, args.runs + 1):
            run = replay(client, proxy, prompt, args.profile, args.effort)
            print(f"run {number}: ttft={run.ttft_s}s total={run.total_s:.0f}s "
                  f"thinking={len(run.reasoning)} chars answer={len(run.content)} chars")
            runs.append(run)

    time.sleep(1)  # let the proxy flush its log
    settings = BenchmarkSettings(
        args.config, args.prompt, args.profile, args.effort, config.thinking.budget_message, current_commit()
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"benchmark-{datetime.now():%Y%m%d-%H%M%S}.md"
    path.write_text(render(settings, runs, proxy_log.read()), encoding="utf-8")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
