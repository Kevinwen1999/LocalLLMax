"""A recall run's results file: what the run has measured so far, kept on disk as it goes.

Each record is one JSON line, appended as soon as it is known: a planted conversation's turn
replies, an answer, the proxy log lines the report reads. A run cut short (a shutdown, a killed
task) keeps every record written before it stopped, and `--resume` picks the run up from them.
The judging and the report read the answers from this file, so a resumed run's report covers
both parts.

The file sits beside the store the run's conversations go to, since a resumed run must add its
conversations to that same store: `evals.at_commit` runs the eval in a worktree it throws away,
and the config's store is this checkout's.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

from evals.runtime import Reply

Suite = Literal["planted", "longmemeval"]


class AdditionCounts(NamedTuple):
    """What the proxy added for one question: the retrieved snippets on the question, and the
    lookups the model made in its answer."""

    snippets: int
    lookups: int


@dataclass
class Answer:
    """One question asked of a profile, and what it answered."""

    profile: str
    suite: Suite
    # The planted conversation, or the LongMemEval question id.
    source: str
    # The fact type, or the LongMemEval question type.
    kind: str
    question: str
    expected: str
    reply: Reply
    judge_prompt: str
    # How many compactions the fact had gone through when asked about: for a planted fact,
    # those since it left the model's view; for LongMemEval, all of the conversation's. None
    # for a profile that doesn't compact.
    compactions: int | None = None
    correct: bool | None = None
    # What the proxy added for the question; None where it keeps no transcript (passthrough).
    added: AdditionCounts | None = None

    @property
    def key(self) -> AnswerKey:
        return AnswerKey(self.profile, self.suite, self.source, self.question)


class AnswerKey(NamedTuple):
    """What tells one answer of a run from another: a resumed run doesn't ask it again."""

    profile: str
    suite: Suite
    source: str
    question: str


@dataclass(frozen=True)
class RunPart:
    """One stretch of a run, from its start or a resume to the last record it wrote."""

    started: datetime
    last_record: datetime
    answers: int
    # The code the part ran.
    commit: str
    # For a resumed part, the last answer before it, as "profile / source"; None for the first
    # part, or a resume before any answer.
    resumed_after: str | None = None


@dataclass
class RunResults:
    """What a run's results file holds."""

    answers: list[Answer] = field(default_factory=list)
    # Each planted conversation's turn replies, by profile, for time to first token, cache hits,
    # loops and budget cuts. A conversation replayed after a resume counts with its latest replay.
    turns: dict[str, list[list[Reply]]] = field(default_factory=dict)
    # The proxy log lines the report reads, from every part of the run.
    proxy_log: str = ""
    parts: list[RunPart] = field(default_factory=list)


class ResultsFile:
    """A run's results file. `start` begins one for a new run, `resume` carries on an existing
    one; the `record_` methods append to it, and `read` gives everything in it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        records = self._records()
        self.run_id: str = records[0]["run_id"]
        # Which part of the run goes on now: 1, or one more after each resume.
        self.part = sum(record["record"] in ("started", "resumed") for record in records)

    @classmethod
    def start(cls, path: Path, run_id: str, commit: str, options: dict[str, Any]) -> ResultsFile:
        """A results file for a new run, with the eval options it runs with."""
        if path.exists():
            raise FileExistsError(f"{path} exists: resume that run, or start one with another id")
        path.parent.mkdir(parents=True, exist_ok=True)
        _append(path, {"record": "started", "run_id": run_id, "commit": commit, "options": options})
        return cls(path)

    @classmethod
    def resume(cls, path: Path, commit: str, options: dict[str, Any]) -> ResultsFile:
        """The results file of an interrupted run, carried on from here. The options must be
        the ones the run started with, or the report would mix two kinds of run."""
        if not path.exists():
            raise FileNotFoundError(f"{path} doesn't exist: no run to resume there")
        started_with = cls(path)._records()[0]["options"]
        if started_with != options:
            raise ValueError(f"the run started with other options; resume it with the same ones: {started_with}")
        if not path.read_bytes().endswith(b"\n"):
            # The last record was cut off: the next one starts on a line of its own.
            with path.open("a", encoding="utf-8") as f:
                f.write("\n")
        _append(path, {"record": "resumed", "commit": commit})
        return cls(path)

    def record_turns(self, profile: str, source: str, replies: list[Reply]) -> None:
        _append(self.path, {"record": "turns", "profile": profile, "source": source,
                            "replies": [asdict(reply) for reply in replies]})

    def record_answer(self, answer: Answer) -> None:
        fields = asdict(answer)
        del fields["correct"]  # judged afterwards, from this file
        _append(self.path, {"record": "answer", **fields})

    def record_proxy_log(self, lines: str) -> None:
        if lines:
            _append(self.path, {"record": "proxy_log", "lines": lines})

    def read(self) -> RunResults:
        results = RunResults()
        turns: dict[tuple[str, str], list[Reply]] = {}
        log: list[str] = []
        part: dict[str, Any] = {}
        for record in self._records():
            at = datetime.fromisoformat(record["at"])
            what = record["record"]
            if what in ("started", "resumed"):
                if part:
                    results.parts.append(RunPart(**part))
                last = results.answers[-1] if results.answers else None
                part = {"started": at, "answers": 0, "commit": record["commit"],
                        "resumed_after": f"{last.profile} / {last.source}" if what == "resumed" and last else None}
            elif what == "turns":
                turns[record["profile"], record["source"]] = [Reply(**reply) for reply in record["replies"]]
            elif what == "answer":
                results.answers.append(_answer(record))
                part["answers"] += 1
            elif what == "proxy_log":
                log.append(record["lines"])
            part["last_record"] = at
        results.parts.append(RunPart(**part))
        by_profile: defaultdict[str, list[list[Reply]]] = defaultdict(list)
        for (profile, _), replies in turns.items():
            by_profile[profile].append(replies)
        results.turns = dict(by_profile)
        results.proxy_log = "".join(log)
        return results

    def _records(self) -> list[dict[str, Any]]:
        records = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a record cut off by whatever stopped the run
        return records


def _append(path: Path, record: dict[str, Any]) -> None:
    line = json.dumps({**record, "at": datetime.now().isoformat()}, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def _answer(record: dict[str, Any]) -> Answer:
    fields = {k: v for k, v in record.items() if k not in ("record", "at")}
    added = fields.pop("added")
    return Answer(**{**fields, "reply": Reply(**fields["reply"])},
                  added=None if added is None else AdditionCounts(*added))
