# Recall eval, 2026-12-02: v2 against the v1 baseline

This is the acceptance run for v2 (ticket #38, spec #28, stories 44–46). It ran `python -m evals.recall --longmemeval 30` with retrieval and the lookup tool on, at the same settings as the v1 baseline of 2026-12-01 (`recall-eval-2026-12-01.md`, ticket #29). Only the code changed.

**Verdict: v2 meets the bar.**
- **LongMemEval-30:** 28/30, up from 10/30.
- **Time to first token on planted turns:** lower, not higher.
- **Planted facts:** no drop.

One problem showed up: three empty answers on the managed profile. They are a known generation fault that the baseline saw once, and they need a ticket of their own (see the end).

## Settings

Everything is as in the baseline, except the commit and the store:

- **Commit:** `2e425ba` (branch `v2-eval-38`). This is #35–#37 (the lookup tool on non-streamed and streamed replies, and the governor across lookup rounds) on top of main at `2ce3d3b`, plus the eval changes of #38. The working tree was clean.
- **Command:** `python -u -m evals.recall --config eval-v2.toml --profiles qwen3.8-managed,qwen3.8-fast,qwen3.8-passthrough --longmemeval 30`.
  - `eval-v2.toml` is the baseline's `eval-baseline.toml` with one change: `[store] path = "data/eval-v2.db"`.
  - The v2 settings aren't in that file, so they are the code's defaults:
    - relevance floor 0.5;
    - allowance 1,000 tokens;
    - clip window 1,200 characters;
    - short queries under 200 characters;
    - query embedding timeout 0.5 s;
    - at most 3 lookups per reply.
  - All three profiles run with retrieval and the lookup tool on, which is their default. The passthrough profile has neither.
- **llama.cpp, models, context, KV cache, compaction and thinking settings, filler pastes, judge and LongMemEval subset:** as in the baseline.
  - Build b12835.
  - Qwen3.8-27B Q4_K_M on the RTX 3090 with 64K context.
  - Qwen3.5-4B worker and nomic-embed-text-v1.5 on the RTX 3070.
  - Trigger 24,576 tokens, target 16,384.
  - Scripted turns at low thinking; questions at each profile's default.
  - 2,500-token pastes.
  - The main model as judge, with LongMemEval's prompts.
  - The first 30 questions, taking the types in turn.
- **Duration:** 02:45 to 10:04, about 7 hours 20 minutes. The baseline took 7 hours 10 minutes.
- **Raw report:** `evals/reports/recall-20261202-024535.md` (gitignored). The conversations are in `data/eval-v2.db` (gitignored).

## Summary

| | Baseline (v1) | v2 |
|---|---|---|
| **LongMemEval-30, qwen3.8-managed** | **10/30 (33%)** | **28/30 (93%)** |
| Planted facts, qwen3.8-managed | 14/18 | 15/18 |
| Planted facts, qwen3.8-fast | 17/18 | 18/18 |
| Planted facts, qwen3.8-passthrough | 18/18 | 17/18 |
| TTFT median, planted turns, managed | 2.95 s | 2.14 s |
| TTFT median, planted turns, fast | 2.49 s | 2.01 s |
| TTFT median, planted turns, passthrough | 2.19 s | 2.04 s |
| Cache hit, turns 2+ (managed / fast / passthrough) | 85% / 84% / 90% | 81% / 85% / 92% |
| Thinking loops ended | 0/43 per profile | 0/43 per profile |

The bar, criterion by criterion:

- **"Clearly better LongMemEval recall than the baseline": met.** 28/30 against 10/30. The baseline write-up put the noise at one to three questions, and this gap is eighteen.
- **"Median time to first token up by no more than about 0.5 s": met, on the measure the baseline has.** The planted turns' median fell on every profile.
  - **Passthrough fell too, though v2 doesn't change it.** So part of the drop is run-to-run variation, not v2.
  - **LongMemEval questions have no baseline to compare.** This run also measured time to first token on them: a median of 17.3 s. That number mostly measures a full reprocess, because each question comes right after a compaction, which changes the prompt's start in v1 as in v2.
- **"No drop in planted-fact recall": met.**
  - **Managed and fast each gained one.**
  - **Passthrough lost one, to a judge disagreement.** Its answer, "peer-reviewed sources published after 2015", is the expected answer, and the baseline's judge marked the same answer wrong for managed. Passthrough runs no v2 code.

Both runs are single runs judged by the model under test.

**Failures:** none. All 84 answers came back and were judged. No request hit the context limit, and the largest prompt was 35,446 tokens against a 64K context.

## LongMemEval

| Question type | Baseline | v2 |
|---|---|---|
| single-session-user | 2/5 | 5/5 (including the abstention question) |
| single-session-assistant | 1/5 | 5/5 |
| single-session-preference | 3/5 | 4/5 |
| multi-session | 1/5 | 5/5 |
| knowledge-update | 1/5 | 4/5 (the abstention question missed) |
| temporal-reasoning | 2/5 | 5/5 |
| **Overall** | **10/30** | **28/30** |

The baseline's misses fell into two groups that compaction had dropped: the topic or the detail. v2 recovers them. Examples:
- the 38 subjects of the binaural-beats study;
- the move after 27. Kg2 in the chess game;
- both March doctor's appointments, with their dates.

Each question's history still went through 7 to 9 compactions. The detail came back from the transcript.

**Snippets did the work, not the lookup tool.**
- **Retrieval:** it added 4 to 14 snippets to every LongMemEval question (6.6 per managed answer, planted facts included). It ran 463 times in all.
- **The lookup tool:** the model called it once in the whole run, on a planted question it answered right. It never called it on a LongMemEval question. With retrieval on, this run can't say whether the tool adds anything. Answering that would take a retrieval-only run.

**The two misses:**
- **031748ae_abs (abstention):** the question asks about a role the user never had. The model answered from the role they did have. The baseline made the same kind of miss on this type.
- **09d032c9 (preference):** the model gave general battery tips without building on the power bank the user had bought. The snippets were there (14 of them); the model didn't use the preference.

## Planted facts

- **passthrough:** 17/18. The one miss is the judge disagreement above.
- **fast:** 18/18.
- **managed:** 15/18. All three misses are **empty answers** in the coding conversation, on three branches asked one after another from the same final history. Each fact had gone through 4 compactions.
  - Each reply's thinking states the exact answer, then the turn ends without writing it. They are 31 to 176 tokens long, with `finish_reason` stop. Examples:
    - "Need answer: 7 delivery attempts total; first backoff delay ... is 250ms ... Final."
    - "Answer simple. Need maybe no tool. "It's RelayDispatcher in internal/relay/dispatch.go." One sentence. Ensure no confusion. Final."
  - So the memory was there. Retrieval had put the facts in front of the model, and the fast profile (thinking off) answered the same three questions correctly.
  - This is the generation fault the baseline saw once in 84 answers. Here it is 3 in 84.
  - One trace mentions the tool ("Need maybe no tool"). So having the lookup tool in the prompt may make it more likely, though one run can't show that.

## Compaction

| | Baseline | v2 |
|---|---|---|
| Compactions | 234 | 253 |
| Needed a second fold | 23 | 25 |
| Safety valve (left the view unfolded) | 8 (3.4%) | 5 (2.0%) |
| Largest prompt | 33,629 tokens | 35,446 tokens |

The baseline's main failure modes are still there: summaries over budget and core memory over its cap after condensing, and one fold cut off at 4,096 tokens. Retrieval's snippets count toward the trigger (ADR 0006), which is why there are slightly more compactions and a slightly larger prompt.

## Next

- **Empty answers after thinking need their own ticket: #52.** The baseline write-up said they would if they came back. A proxy-side fix could notice a reply with thinking, no text and no tool calls, and ask again. A test run should also check whether offering the lookup tool makes it more likely. The retrieval-only run (`recall-eval-2026-12-02-retrieval-only.md`) had none, against 3 here.
- **Find out whether the lookup tool earns its place: #53.** It was called once. A LongMemEval run with retrieval only (`lookup_tool = false`, through `--longmemeval-profiles`) would show what it adds, if anything. It costs prompt tokens at the start of every compacted conversation. Answered in `recall-eval-2026-12-02-retrieval-only.md`: keep it on.
- **No settings need tuning for the bar.** The floor, allowance and clip window can stay at their defaults. The preference miss, where the snippets were there but unused, is a model behaviour, not a retrieval setting.
