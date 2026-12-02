# Coding standards

The rules a reviewer applies to a change. They are judgement calls. Mechanical rules are enforced by
the checks instead: ruff, mypy (strict) and pytest, run by `.githooks/pre-commit` and CI.

## Vocabulary and decisions

- Names in code, tests, comments, logs and docs use the terms in `GLOSSARY.md`, not the words
  each entry lists under _Avoid_. A new domain term goes into the glossary in the same change.
- A change that contradicts an ADR in `docs/adr/` either follows the ADR or comes with a new ADR
  that replaces it.

## Shape

- **Named types over loose values.** A tuple, or a group of parameters that travel together
  through more than one function, becomes a frozen dataclass or NamedTuple named for the domain
  concept. Examples: `BranchPoint`, `TranscriptRow`, `CompactedView`, `Change`.
- **One home per rule.** Logic that two call sites need lives in one function, beside the data it
  works on. Two branches of a change shouldn't each carry their own copy.

## Background work

- A job that works through a backlog (compaction, embedding) moves past an item it fails and
  leaves that item for the next run. Only a failure that would hit every item stops the run:
  the upstream is down or loading, or serves the wrong model. Check for the item that fails
  every time, such as an input the upstream can't take, and confirm it can't hold up the items
  behind it.

## Tests

- Tests sit at the HTTP boundary with the fake llama-servers in `tests/fakes.py`. Hardware
  behaviour is checked by the evals.
- A helper that more than one test file needs lives in the shared module whose subject it fits
  (`tests/conversations.py`, `tests/compacting.py`, `tests/retrieving.py`, `tests/samples.py`). `tests/test_conventions.py`
  catches one copied between test files.
- Test names state the behaviour in glossary terms.

## Keeping things current

- **Renames and behaviour changes** reach every mention: comments, docstrings, log messages,
  error texts and test names. Stale wording left behind counts as a defect.
- **Behaviour a user or operator can see** (an endpoint, a config key, a CLI flag, what a
  profile does) is described in the README in the same change.
