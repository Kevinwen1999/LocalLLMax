"""Scripted multi-turn conversations for the runtime eval.

Each turn's user message is fixed, so runs are comparable; the model's replies (with their
reasoning) are appended to the history the way a harness would, so later turns extend the
earlier prompt and should be served mostly from the engine's cache.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScriptedConversation:
    name: str
    system: str
    user_turns: tuple[str, ...]


CODING = ScriptedConversation(
    name="coding",
    system="You are a careful senior Python engineer. Answer concisely, with code where it helps.",
    user_turns=(
        "Write a function `parse_duration(s)` that turns strings like '1h30m', '45s' or '2h' into seconds.",
        "Add support for days, e.g. '2d4h'. Keep the existing behaviour.",
        "Raise a ValueError with a helpful message for malformed input like '1x' or ''.",
        "Write pytest tests covering the cases so far, including the error cases.",
        "Now make it accept whitespace between parts, like '1h 30m', and update the tests.",
        "Summarise the final behaviour of parse_duration in three bullet points.",
    ),
)

RESEARCH = ScriptedConversation(
    name="research",
    system="You are a patient physics tutor. Explain clearly and check understanding.",
    user_turns=(
        "Why is the sky blue? Keep it to one paragraph.",
        "Then why are sunsets red and orange?",
        "How does this relate to the inverse fourth power of wavelength you mentioned?",
        "Would the sky on Mars look different, and why?",
        "Give me a quick three-question quiz on what we covered.",
        "My answers: 1) shorter wavelengths scatter more, 2) longer path through air, 3) dust. Grade them.",
    ),
)

CONVERSATIONS = (CODING, RESEARCH)
