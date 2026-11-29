"""Scripted conversations for the recall eval, with planted facts.

Each conversation states facts early (names, decisions, constraints, numbers, code
identifiers), changes one and retracts another along the way, and pastes long filler between
them. Facts stated early go through several compactions before they are asked about, facts
stated midway through the later pastes one or two, and the last ones none: those are still in
view, and check the questions rather than the memory.

A fact belongs to the turn that states its current value (for an updated fact, the update),
which is what the eval counts compactions from.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

FactKind = Literal["name", "decision", "constraint", "number", "identifier", "updated", "retracted"]


@dataclass(frozen=True)
class Fact:
    kind: FactKind
    question: str
    # The correct answer, as the judge is shown it.
    answer: str


@dataclass(frozen=True)
class Turn:
    text: str
    facts: tuple[Fact, ...] = ()


@dataclass(frozen=True)
class Filler:
    """A long paste with a short request, unrelated to the facts, to push turns past compaction."""

    seed: int


@dataclass(frozen=True)
class PlantedConversation:
    name: str
    system: str
    turns: tuple[Turn | Filler, ...]
    filler_request: str
    filler_style: Literal["code", "notes"]

    @property
    def facts(self) -> list[Fact]:
        return [fact for turn in self.turns if isinstance(turn, Turn) for fact in turn.facts]


# Characters per token in the main model's tokenizer, roughly, for each style of filler.
CHARS_PER_TOKEN = {"code": 3, "notes": 4}


def filler_text(conversation: PlantedConversation, filler: Filler, tokens: int) -> str:
    """The filler paste, about `tokens` long, the same on every run."""
    rng = random.Random(f"{conversation.name}-{filler.seed}")
    chars = tokens * CHARS_PER_TOKEN[conversation.filler_style]
    body = _code(rng, chars) if conversation.filler_style == "code" else _notes(rng, chars)
    return f"{conversation.filler_request}\n\n{body}"


_NOUNS = ["record", "batch", "ledger", "cursor", "segment", "bucket", "token", "window", "frame", "chunk", "entry"]
_VERBS = ["load", "merge", "split", "scan", "flush", "trim", "pack", "sort", "check", "copy", "fold"]


def _code(rng: random.Random, chars: int) -> str:
    lines = ["# legacy_utils.py: inherited from an old reporting tool", ""]
    while sum(len(line) + 1 for line in lines) < chars:
        verb, noun, other = rng.choice(_VERBS), rng.choice(_NOUNS), rng.choice(_NOUNS)
        k = rng.randint(2, 97)
        lines += [
            f"def {verb}_{noun}_{k}(items, limit={k}):",
            f'    """{verb.capitalize()} each {noun} into a {other}, up to the limit."""',
            f"    out = []",
            f"    for i, item in enumerate(items):",
            f"        if i >= limit:",
            f"            break",
            f"        out.append(({noun}_key(item), item * {rng.randint(2, 9)} % {rng.randint(11, 89)}))",
            f"    return sorted(out)",
            "",
        ]
    return "```python\n" + "\n".join(lines) + "\n```"


_TOPICS = ["river sediment", "medieval trade fairs", "bird migration", "glacier retreat", "coral bleaching",
           "early printing presses", "monsoon timing", "soil microbes", "canal building", "wind patterns"]
_CLAIMS = ["varies strongly by season", "was measured at only a few sites", "depends on local geology",
           "is poorly documented before 1900", "shows a slow long-term trend", "differs between regions",
           "was first described in field surveys", "is still debated among specialists"]


def _notes(rng: random.Random, chars: int) -> str:
    lines: list[str] = []
    while sum(len(line) + 1 for line in lines) < chars:
        topic, claim = rng.choice(_TOPICS), rng.choice(_CLAIMS)
        lines.append(
            f"- Reading note {len(lines) + 1}: the literature on {topic} {claim}; one survey covered "
            f"{rng.randint(12, 480)} samples and another {rng.randint(12, 480)}, with no agreed method."
        )
    return "\n".join(lines)


def _filler(count: int, start: int) -> tuple[Filler, ...]:
    return tuple(Filler(seed) for seed in range(start, start + count))


CODING = PlantedConversation(
    name="coding",
    system="You are a careful senior backend engineer. Answer concisely.",
    filler_request="Unrelated: here's an old module I'm cleaning up. In one sentence, what does it do?",
    filler_style="code",
    turns=(
        Turn(
            "I'm starting a new service called driftwood: a webhook relay that receives webhooks and "
            "forwards them to customer endpoints. We'll write it in Go 1.22. Suggest a package layout.",
            (
                Fact("name", "What is the service we're building called?", "driftwood"),
                Fact("decision", "Which language and version did we pick for the service?", "Go 1.22"),
            ),
        ),
        Turn(
            "Hard constraint: the service must never log request bodies, because they can contain "
            "customer secrets. How do we enforce that in the logging setup?",
            (Fact("constraint", "What must the service never log, and why?",
                  "Request bodies, because they can contain customer secrets"),),
        ),
        Turn(
            "For retries: up to 7 attempts, with exponential backoff starting at 250 ms. Sketch the retry loop.",
            (Fact("number", "How many delivery attempts do we make, and what is the first backoff delay?",
                  "7 attempts, starting at 250 ms"),),
        ),
        Turn(
            "The main type should be called RelayDispatcher and live in internal/relay/dispatch.go. "
            "Write its struct definition.",
            (Fact("identifier", "What is the main type called and which file is it in?",
                  "RelayDispatcher, in internal/relay/dispatch.go"),),
        ),
        Turn("We'll use Redis for the retry queue. How should the queue keys be laid out?"),
        Turn("Also expose a Prometheus metrics endpoint on port 9102. Which metrics should it have first?"),
        *_filler(4, 0),
        Turn(
            "Change of plan: switch the retry queue from Redis to NATS JetStream, and drop Redis entirely. "
            "What changes in the retry loop?",
            (Fact("updated", "What does the retry queue run on?",
                  "NATS JetStream"),),
        ),
        Turn(
            "And drop the metrics endpoint entirely; we'll do metrics much later. Remove it from the plan.",
            (Fact("retracted", "Does the service expose a metrics endpoint, and on which port?",
                  "No: the metrics endpoint was dropped from the plan, and metrics will come much later"),),
        ),
        *_filler(4, 4),
        Turn(
            "The relay's public HTTPS listener should be on port 8443. Show the server setup.",
            (Fact("number", "Which port does the relay's public HTTPS listener use?", "8443"),),
        ),
        *_filler(4, 8),
        Turn(
            "Each delivery attempt should time out after 12 seconds. Where does that timeout go?",
            (Fact("number", "How long may a single delivery attempt take before it times out?", "12 seconds"),),
        ),
    ),
)

RESEARCH = PlantedConversation(
    name="research",
    system="You are a helpful research assistant. Answer concisely.",
    filler_request="Here are more of my raw reading notes, unrelated to the paper. Reply with one key takeaway.",
    filler_style="notes",
    turns=(
        Turn(
            "Hi, I'm Marisol. I'm writing a paper on urban heat islands in mid-sized cities. "
            "What angle would you suggest?",
            (
                Fact("name", "What is the user's name?", "Marisol"),
                Fact("decision", "What is the user's paper about?", "Urban heat islands in mid-sized cities"),
            ),
        ),
        Turn(
            "Constraint from my supervisor: only peer-reviewed sources published after 2015. "
            "Which databases should I search?",
            (Fact("constraint", "Which sources is the user allowed to use?",
                  "Only peer-reviewed sources published after 2015"),),
        ),
        Turn(
            "The paper is due on 14 March and the limit is 6,000 words. How should I split the sections?",
            (Fact("number", "When is the paper due?", "14 March"),),
        ),
        Turn(
            "My case-study city is Tampere, and the dataset I'll use is called HELIOS-3. How do I cite a dataset?",
            (Fact("identifier", "Which case-study city and which dataset is the user using?",
                  "Tampere, with the HELIOS-3 dataset"),),
        ),
        Turn("I also want a section comparing green roofs with cool pavements. Outline it."),
        *_filler(4, 0),
        Turn(
            "Update: the word limit has been cut from 6,000 to 4,500 words. Re-split the sections.",
            (Fact("updated", "What is the paper's word limit?", "4,500 words"),),
        ),
        Turn(
            "And drop the green roofs versus cool pavements section entirely, it won't fit.",
            (Fact("retracted", "Does the paper still have a section comparing green roofs with cool pavements?",
                  "No: that section was dropped because it won't fit"),),
        ),
        *_filler(4, 4),
        Turn(
            "I've decided to submit the paper to the journal Urban Climate. What does it expect from authors?",
            (Fact("decision", "Which journal is the user submitting the paper to?", "Urban Climate"),),
        ),
        *_filler(4, 8),
        Turn(
            "My co-author on the paper is Dr. Okafor. How should we split the writing?",
            (Fact("name", "Who is the user's co-author?", "Dr. Okafor"),),
        ),
    ),
)

PLANTED = (CODING, RESEARCH)
