"""Engine output samples shared by several test modules."""

from __future__ import annotations

from typing import Any

from localllmax.governor import BUDGET_REACHED_LOG

# A leading space and no trailing newline, so the forced message tokenizes the same as the
# re-rendered history and the next turn stays cached (runtime eval, 2026-11-28).
BUDGET_MESSAGE = (
    " Considering the limited time by the user, I have to give the solution based on the thinking directly now."
)

LOOPING = ["Let me reconsider the problem again. "] * 15
# Reasoning in two streamed pieces: five tokens to the fake engine's one-token-per-word tokenizer.
FIVE_TOKEN_REASONING = ["Light scatters ", "off small molecules."]
# Long enough (several thousand characters) to fill the loop detector's window, but never repeating.
VARIED = [
    f"Step {i}: consider how the {w} of light at {i * 7} nm shifts once it meets air molecule {i * 13}. "
    for i, w in enumerate(
        ["colour", "angle", "phase", "intensity", "spectrum", "path", "speed", "density", "scatter", "result"] * 6
    )
]

# What llama-server b12835 returns when the prompt doesn't fit (captured from the real server).
ENGINE_OVERFLOW: dict[str, Any] = {
    "error": {
        "code": 400,
        "message": "request (70120 tokens) exceeds the available context size (65536 tokens), try increasing it",
        "type": "exceed_context_size_error",
        "n_prompt_tokens": 70120,
        "n_ctx": 65536,
    }
}


def budget_line(completion: str, cut: str) -> str:
    """The proxy log's line for a reply the reasoning budget cut, `cut` saying where."""
    return (
        f"2026-12-04 10:00:00,000 localllmax.governor INFO {BUDGET_REACHED_LOG} profile=qwen3.8-passthrough "
        f"completion={completion} level=medium budget_tokens=4096 reasoning_chars=17000 cut={cut}"
    )
