"""Engine output samples shared by several test modules."""

from __future__ import annotations

from typing import Any

# A leading space and no trailing newline, so the forced message tokenizes the same as the
# re-rendered history and the next turn stays cached (runtime eval, 2026-11-28).
BUDGET_MESSAGE = (
    " Considering the limited time by the user, I have to give the solution based on the thinking directly now."
)

LOOPING = ["Let me reconsider the problem again. "] * 15


def numbered_words(start: int, stop: int) -> str:
    """Reasoning of `stop - start + 1` tokens to the fake engine's tokenizer, each word its number."""
    return " ".join(f"w{k}" for k in range(start, stop + 1))


# Reasoning a ten-token budget cuts at a line end: a line ends at twelve tokens, past the budget,
# and the engine writes the budget message after it once the proxy ends the thinking there.
CUT_AT_A_LINE_END = f"{numbered_words(1, 12)}\n{BUDGET_MESSAGE}"
# Reasoning the engine cuts at a ten-token budget: a line ends inside the budget only, and 200
# tokens past it the engine writes the budget message.
CUT_BY_THE_ENGINE = f"{numbered_words(1, 6)}\n{numbered_words(7, 210)}{BUDGET_MESSAGE}"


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
