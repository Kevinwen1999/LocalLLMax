"""The hardware evals' own setup, checked without a GPU: a mistake here costs a run of hours."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import httpx
import pytest

from evals.planted import CHARS_PER_TOKEN, PLANTED, Filler, PlantedConversation, Turn
from evals.recall import DEFAULT_FILLER_TOKENS, DEFAULT_TURN_EFFORT, Answer, Evaluation, Proxy, Settings, render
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
