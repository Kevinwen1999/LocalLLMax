# Recall eval, 2026-12-01: the v1 baseline for v2

This is the v1 baseline that v2's retrieval has to beat (ticket #29, spec #28, story 43). It is `python -m evals.recall --longmemeval 30` on the target machine. It ran after the compaction fix (#40) and before any v2 code.

To rerun it for v2, match everything below and change only the code.

- **Commit:** `b3b9d4e` (main, after PR #41).
- **Command:** `python -u -m evals.recall --config eval-baseline.toml --profiles qwen3.8-managed,qwen3.8-fast,qwen3.8-passthrough --longmemeval 30`. `eval-baseline.toml` is `localllmax.toml` at that commit with one change: `[store] path = "data/eval-baseline.db"`.
- **llama.cpp:** build b12835 (CUDA 12.4).
- **Main model:** Qwen3.8-27B Q4_K_M on the RTX 3090, with 64K context, q8_0 KV cache and MTP off.
- **Worker:** Qwen3.5-4B Q6_K on the RTX 3070, with 16K context.
- **Embeddings:** nomic-embed-text-v1.5 Q8_0 on the RTX 3070. They are stored but not yet used.
- **Compaction settings** (all defaults):
  - trigger 24,576 tokens, target 16,384;
  - fold chunk 24,000 characters;
  - summary budget 600 words;
  - core memory cap 25 facts, consolidated down to 20;
  - worker replies capped at 4,096 tokens.
- **Thinking:**
  - scripted turns at low (1,024 tokens);
  - questions at each profile's default: managed medium (4,096), fast off, passthrough medium.
- **Filler pastes:** 2,500 tokens.
- **Judge:** the main model, with LongMemEval's own prompts. Published LongMemEval numbers use GPT-4o as the judge, so they compare only loosely with these.
- **LongMemEval subset:** the first 30 questions of `longmemeval_s_cleaned.json`, taking each question type in turn by lowest question id. They run on `qwen3.8-managed` only.
- **Duration:** 01:51 to 09:00, about 7 hours 10 minutes.
- **Raw report:** `evals/reports/recall-20261201-015059.md` (gitignored). The conversations are in `data/eval-baseline.db` (gitignored).

## Summary

| | qwen3.8-managed | qwen3.8-fast | qwen3.8-passthrough |
|---|---|---|---|
| **LongMemEval-30** | **10/30 (33%)** | — | — |
| Planted facts | 14/18 (78%) | 17/18 (94%) | 18/18 (100%) |
| TTFT median (planted turns) | 2.95 s | 2.49 s | 2.19 s |
| Cache hit, turns 2+ | 85% | 84% | 90% |
| Thinking loops ended | 0/43 | 0/43 | 0/43 |

**The bar for v2 is 10/30 on LongMemEval.** This is a single run judged by the model under test, so a difference of one to three questions is within noise.

**Failures:** none. Every one of the 84 answers (18 planted facts × 3 profiles, plus 30 LongMemEval questions) came back and was judged. No request hit the context limit. The largest prompt before a compaction was 33,629 tokens, against a 64K context. The aborted first attempt at this run had grown past 64K, which is the bug fixed in #40.

## LongMemEval

| Question type | Right |
|---|---|
| single-session-user | 2/5 (one of them an abstention question) |
| single-session-assistant | 1/5 |
| single-session-preference | 3/5 |
| multi-session | 1/5 |
| knowledge-update | 1/5 (one of them an abstention question) |
| temporal-reasoning | 2/5 |
| **Overall** | **10/30** |

Every question's history went through 7 to 9 compactions before the question was asked. The 20 misses fall into three groups:

- **Topic gone (8).** The model says the topic never came up. Examples: an asylum application, a binaural-beats study, a chess game, a list of jobs for seniors, where the user keeps their old sneakers. Four of the five single-session-assistant questions are in this group or the next. A specific the *assistant* gave is the first thing a fold drops.
- **Topic kept, detail gone (9).** The model knows the topic but not the number or date it is asked for. Examples: the commute time, the count of mummies, a fundraising goal, the date a book was finished. Temporal and multi-session questions fail here, because the date or the second occurrence wasn't kept.
- **Wrong or stale detail (3).** Examples: the total of a collection given instead of the new additions; the current team size given for both "then" and "now". One abstention question was answered with a fact from a different role instead of saying the history doesn't say.

None of these are crashes or cut-off answers. Every miss is memory that compaction no longer holds, which is what v2's retrieval of the transcript is for. The transcript still has every word.

## Planted facts

- **passthrough:** 18/18.
- **fast:** 17/18. The one miss says the metrics endpoint was removed, which is right. It also invents that "all associated instrumentation code" was removed. The judge marked it wrong.
- **managed:** 14/18. The four misses:
  - **Due date of the paper: memory loss.** The worker never wrote "14 March" into the summary or core memory, from the first compaction on. Both stayed small, at 179 words and 7 facts, so this is an omission by the worker, not a size limit at work.
  - **Retracted metrics endpoint: empty answer.** The reply's reasoning recalls the fact correctly ("Metrics and Prometheus endpoint on 9102 removed ... So no."), then the model ended its turn without writing an answer. This is a generation fault, not a memory loss. It happened once in 84 answers.
  - **Allowed sources: judge disagreement.** The answer, "peer-reviewed sources published after 2015", matches the expected answer. It then adds a remark about the dataset, and the judge marked it wrong.
  - **Retracted section on green roofs: borderline.** The answer says the section is no longer in the plan, but not that it was dropped for length. It also hedges that the topic may come up elsewhere.

On 2026-11-29, before #40, managed scored 17/18. One planted conversation per profile is too few to read much into that drop. Only one of the three new misses is a real memory loss.

## Compaction under #40's limits

The limits from #40 held across every conversation:

| | 2026-11-29 (before #40) | This run |
|---|---|---|
| Summary length at the end | 8,600–9,600 characters | 274–659 words (budget 600, +10% allowed) |
| Core memory at the end | 38–40 facts; one conversation down to 1 | 11–25 facts (cap 25) |
| Largest prompt | past 64K in the aborted run | 33,629 tokens |

- **Compactions:** 234 in all.
- **Second fold needed:** 23 compactions. The first fold failed and the second worked for 15 of them.
- **Safety valve:** fired 8 times (3.4% of compactions), across 7 of the 30 LongMemEval conversations. Both folds failed, so the turns left the view unfolded and the summary and core memory stayed as they were.
- **Why folds failed:**
  - mostly, the worker didn't condense the summary or merge core memory under its limit within three tries (it copies the text back nearly unchanged);
  - 12 folds were cut off at the token limit;
  - 4 folds were rejected for wiping most of core memory at once.
- **The valve doesn't show up in the score.** 4 of the 7 questions whose conversation took a valve fold were answered right, against 6 of the other 23.

## For the v2 run

- Rerun with the same command and settings on the v2 commit. Compare LongMemEval per type and overall, and the planted facts.
- The "topic gone" and "detail gone" groups (17 of 20 misses) are what retrieval and the lookup tool target. "Wrong or stale detail" needs the right snippet *and* the model to prefer it over core memory.
- The empty answer after thinking is worth watching. If it recurs in the v2 run, it needs its own ticket.
