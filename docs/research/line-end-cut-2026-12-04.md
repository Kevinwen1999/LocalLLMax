# Line-end cut, 2026-12-04: the budget message lands one or two tokens past the line end

Ticket #72. Since #61, once the reasoning budget is spent, the proxy ends a streamed reply's thinking at the first line end. In #63's benchmark the proxy logged `cut=line_end` for all 10 cuts, yet in 8 of them the budget message started a word or two into the next line (`But Considering…`, `- Cost Considering…`).

**Verdict: the cause is confirmed.** Between the line end and the budget message, the engine decodes 1 or 2 more tokens, 5 cuts out of 5. Two things let them through:

- The token the engine is already decoding when it sends the line-end event. The #61 measurement found this one token in 4 of 4 runs.
- The tokens it decodes while the proxy's `reasoning_end` call is on its way. That call took 33–34 ms here, about one decode step at this model's ~31 tokens/s.

As the maintainer decided at triage, nothing changes in how the cut is made. The docs now say a line-end cut lands at the line end or a token or two past it.

## Setup

- **Commit:** `39e8554` (branch `line-end-cut-72`). It is main (`8dc939b`) plus one change: the `thinking budget reached` line of a line-end cut gains two fields.
  - `control_ms`: how long the engine took to answer the `reasoning_end` call. The proxy decides to cut without waiting on the tokenizer, so it sends the call as soon as it sees the line-end event.
  - `past_line_end`: the reasoning between the line end and the budget message.
- **Config:** `eval-v2.toml`, with the budget message as shipped.
- **Command:** `python -m evals.at_commit 39e8554 --config eval-v2.toml benchmark --runs 5`, 18:26 to 19:02. This is the benchmark's default prompt (`evals/prompts/hydropulse-launch.md`), under `qwen3.8-passthrough` at `reasoning_effort` medium: a 4,096-token budget and a 200-token wait for a line end, streamed.
- **Raw report:** `evals/reports/benchmark-20261204-190240.md`, committed with this write-up.
- **Logs (gitignored):**
  - `logs/up-39e8554-20261204-182620.log`, the proxy's `thinking budget reached` and usage lines;
  - `logs/benchmark-72-run.out`, each run's total time.
- **Engines, models, hardware:** as in #62 and #63: llama.cpp b12835, Qwen3.8-27B Q4_K_M on the RTX 3090, nothing else on the GPUs.
- **Token counts:** each `past_line_end` text was tokenized on its own, with the model's vocabulary: `tools/llama.cpp/b12835/llama-tokenize.exe -m <Qwen3.8-27B-Q4_K_M.gguf> -p <text> --no-bos`. The text follows a line end, which the tokenizer always splits at, so a count on its own matches the count in context.

## Figures

| Run | Thinking (tokens / s) | `control_ms` | `past_line_end` | Tokens past the line end |
|---|---|---|---|---|
| 1 | 9,425 / 302 | 34 | `'- '` | 2 (`-`, ` `) |
| 2 | 14,890 / 483 | 34 | `'Then'` | 1 |
| 3 | 12,600 / 408 | 34 | `'Wait'` | 1 |
| 4 | 9,738 / 311 | 33 | `'- Air'` | 2 (`-`, ` Air`) |
| 5 | 19,824 / 652 | 33 | `'OR'` | 1 |

All 5 cuts were `cut=line_end`. The "Thinking (tokens / s)" column is the reply's completion tokens over its total time, answer included: about 31 tokens/s, or 32 ms a token. The control call took one such step every time.

#63's 10 cuts show the same pattern: `But`, `Let`, `- Cost` and `Hmm` before the message in 8 of them, and a line's first character (`"` or `- `) in the other 2. That is 1 or 2 tokens each time, and never zero.

## Why one or two

1. When the proxy reads the line-end event, the engine is already decoding the next token. That token always gets through. This is the #61 measurement, recorded in `docs/research/llama-cpp-qwen35-runtime-facts.md`.
2. The `reasoning_end` call then takes about one decode step to reach the engine and come back. A second token gets through when the engine finishes one inside that window, before it handles the call. The timing explains the 1-or-2 spread. Which one happens depends on where in a decode step the call arrives. The figures don't tell those two cases apart.

The budget message still reads as a sentence after one or two tokens, and the governor still finds it, since all 5 were logged as cuts.

## What changed with this

- The `thinking budget reached` line of a line-end cut carries `control_ms` and `past_line_end`, so every later run shows how far past the line end the cut landed.
- `cut=line_end` now means the cut was *asked for* at a line end. It lands there or a token or two after. The README, the glossary's **Reasoning budget** and **Thinking governor** entries, the `[thinking]` comment in `localllmax.toml`, the governor's docstrings and the evals' "at a line end" wording say so.
- The runtime-facts doc's control-endpoint row adds these figures to #61's.

The fixes #72 listed but didn't choose stay open, should the token or two ever matter:
- ask the engine to stop at the *next* line end;
- hold back what follows the line end until the control call answers.
