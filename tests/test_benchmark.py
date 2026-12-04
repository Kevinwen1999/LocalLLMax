"""The fixed-prompt benchmark's own setup, checked without a GPU: its runs are compared by hand,
so a run's cut must be told right."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from evals.benchmark import BenchmarkSettings, render, replay
from evals.runtime import Reply
from localllmax.governor import BUDGET_REACHED_LOG

SETTINGS = BenchmarkSettings(
    config=Path("eval-v2-caveat.toml"),
    prompt=Path("evals/prompts/hydropulse-launch.md"),
    profile="qwen3.8-passthrough",
    effort="medium",
    budget_message=" Considering the limited time, I answer now, and note briefly anything I did not verify.",
    commit="abc1234",
)


def budget_line(completion: str, cut: str) -> str:
    return (
        f"2026-12-04 10:00:00,000 localllmax.governor INFO {BUDGET_REACHED_LOG} profile=qwen3.8-passthrough "
        f"completion={completion} level=medium budget_tokens=4096 reasoning_chars=17000 cut={cut}"
    )


def test_the_report_tells_each_run_s_budget_cut_from_the_proxy_log() -> None:
    runs = [
        Reply(completion_id="chatcmpl-a", reasoning="Air for retail.\n I answer now.", content="Plan A", ttft_s=0.5,
              total_s=200.0),
        Reply(completion_id="chatcmpl-b", reasoning="Rail.", content="Plan B", ttft_s=0.4, total_s=150.0),
        Reply(completion_id="chatcmpl-c", reasoning="Air?", content="Plan C", ttft_s=0.6, total_s=210.0),
    ]
    proxy_log = "\n".join([budget_line("chatcmpl-a", "line_end"), budget_line("chatcmpl-c", "engine")])

    report = render(SETTINGS, runs, proxy_log)

    assert "| Run | TTFT (s) | Total (s) | Thinking (chars) | Answer (chars) | Budget cut | Loop ended |" in report
    assert "| 1 | 0.50 | 200 | 30 | 6 | at a line end | no |" in report
    assert "| 2 | 0.40 | 150 | 5 | 6 | no | no |" in report
    assert "| 3 | 0.60 | 210 | 4 | 6 | by the engine | no |" in report


def test_a_run_sends_the_prompt_alone_streamed_at_the_profile_and_effort_asked() -> None:
    sent = []

    def proxy(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        event = {"id": "chatcmpl-a", "choices": [{"index": 0, "delta": {"content": "Plan A"}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    with httpx.Client(transport=httpx.MockTransport(proxy)) as client:
        run = replay(client, "http://proxy.test", "Plan a launch.", "qwen3.8-passthrough", "medium")

    # Streamed: only then does the proxy end the thinking at a line end, as it does for a harness.
    assert sent == [{
        "model": "qwen3.8-passthrough",
        "messages": [{"role": "user", "content": "Plan a launch."}],
        "reasoning_effort": "medium",
        "stream": True,
    }]
    assert (run.completion_id, run.content) == ("chatcmpl-a", "Plan A")


def test_the_report_records_what_tells_two_arms_apart() -> None:
    report = render(SETTINGS, [Reply(completion_id="chatcmpl-a", content="Plan A")], proxy_log="")

    assert "Commit: `abc1234`." in report
    assert "Config: `eval-v2-caveat.toml`." in report
    assert (
        'Budget message: `" Considering the limited time, I answer now, and note briefly anything I did not verify."`.'
        in report
    )
    assert "Prompt: `evals/prompts/hydropulse-launch.md`, under `qwen3.8-passthrough` at `reasoning_effort` medium." in report
