# Coding standards

The rules a reviewer applies to a change. They are judgement calls. Mechanical rules are enforced by
the checks instead: ruff, mypy (strict) and pytest, run by `.githooks/pre-commit` and CI.

## Vocabulary and decisions

- Names in code, tests, comments, logs and docs use the terms in `GLOSSARY.md`, not the words
  each entry lists under _Avoid_. A new domain term goes into the glossary in the same change.
- A change that contradicts an ADR in `docs/adr/` either follows the ADR or comes with a new ADR
  that replaces it.
- A change that relies on how llama-server treats a request (a request field, a continuation, what
  a reply holds) cites where that behaviour is established: the research doc
  `docs/research/llama-cpp-qwen35-runtime-facts.md`, or the source of the release the proxy runs
  (`b12835`). A behaviour the doc marks unverified is read in that source first. The fake engine
  in `tests/fakes.py` refuses what that release refuses, so the tests can catch a wrong request.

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
  (`tests/conversations.py`, `tests/compacting.py`, `tests/retrieving.py`, `tests/samples.py`,
  `tests/proxy_logs.py`). `tests/test_conventions.py` catches one copied between test files.
- An eval's parser of the proxy log is tested on what the proxy logs for a request through the
  fake engine (`tests/proxy_logs.py`), never on a line written by hand: a hand-written line goes
  stale while the tests stay green.
- Test names state the behaviour in glossary terms.
- A test that something survives a shutdown (a killed eval, a stopped `up`) resumes from what
  was on disk at the moment of the shutdown. Raising an exception isn't the same: `finally`
  blocks still run, and a shutdown runs none. Example: `shut_down` in `tests/test_evals.py`.

## Eval write-ups

- A write-up in `docs/research/` that compares runs lists every difference between them: commit,
  config, profiles, command. Each run's raw report and config can be traced back from it, and
  so can any log a figure is read from, under a name no later run overwrites.
- Its verdict rests only on results the write-up itself treats as real. A difference it calls
  run-to-run variation can't then count as evidence for the verdict.

## Keeping things current

- **Renames and behaviour changes** reach every mention: comments, docstrings, log messages,
  error texts and test names. Stale wording left behind counts as a defect. To check: for each
  behaviour the change alters, search the repo for its old wording (the name, the log line, the
  phrase that describes it). Every hit is updated or stays true as written. Hits in
  `docs/research/` and `evals/reports/` are records of their day and stay as they are.
- **Behaviour a user or operator can see** (an endpoint, a config key, a CLI flag, what a
  profile does) is described in the README in the same change.
