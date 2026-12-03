# Recall eval, 2026-12-02: retrieval only, against v2 and the v1 baseline

This run answers ticket #53: does the lookup tool add anything to retrieval? The v2 acceptance run (`recall-eval-2026-12-02.md`, #38) had both on and called the tool once, never on a LongMemEval question. This run repeats it with the tool off and retrieval on. Only `lookup_tool` changed.

**Recommendation: keep `lookup_tool` on by default. This run shows no measurable effect of the tool in either direction, and keeping it costs almost nothing now.**
- **No sign it helps.** The model doesn't use it: one call in v2's 48 managed answers, none on LongMemEval. Retrieval does the work.
- **No sign turning it off helps.** Retrieval only scored lower on LongMemEval: 23/30 against 28/30.
  - That gap isn't the tool's doing. v2 made no lookups on these questions, and each new miss reads as run-to-run variation, not lost memory (see [The five new misses](#the-five-new-misses)).
  - But it rules out the hope that recall improves without the tool.
- **Its costs turned out small or already handled.** These are the two costs the ticket named:
  - **Prompt:** the definition is about 470 characters, roughly 120 tokens. It joins the prompt's start at the first compaction and is reprocessed with the rest of the prompt after each compaction, which reprocesses that whole prompt anyway.
  - **Empty answers:** the tool may make them more likely. There were 3 with it on (v2) and none with it off, which fits that guess. Main now continues an empty answer once after its thinking (#52), so an empty answer costs a retry round instead of a wrong answer.
- **So nothing here justifies changing the default.** Kept on, the tool remains the only way to a detail retrieval doesn't bring. 1903aded below is such a case, though the model didn't take it.

## Settings

As in the v2 run, except for the profile and two things that don't touch the answers:
- **One profile, not three.** This run ran one profile's planted facts, not v2's three. Each profile has its own conversations, so the others' absence changes nothing in this one's.
- **A separate worktree.** It ran from one, described under the commit below.

In detail:

- **Commit:** `2e425ba`, the v2 run's commit, with a clean working tree (the report records it).
  - It ran from a separate worktree checked out at that commit. Main has since gained #52's answer retry, which would have hidden whether empty answers come back without the tool.
  - `tools/`, `data/` and `logs/` were linked to the main checkout, so the engine build, models, store and LongMemEval file are the same files.
- **Command:** `python -u -m evals.recall --config eval-v2.toml --profiles qwen3.8-managed-retrieval --longmemeval 30 --longmemeval-profiles qwen3.8-managed-retrieval`.
  - The planted facts ran first and LongMemEval-30 after, the order of the v2 run, all under the one profile.
- **Config:** `eval-v2.toml` as in the v2 run, plus one profile (the file has been in the repo since; it was kept locally then):

  ```toml
  [profiles."qwen3.8-managed-retrieval"]
  kind = "managed"
  upstream = "main"
  upstream_model = "qwen3.8-27b"
  default_thinking_level = "medium"
  lookup_tool = false
  ```

  That is `qwen3.8-managed` with the lookup tool off; retrieval stays on, its default.
- **Retrieval settings:** the code's defaults, as in v2 (the report records them): relevance floor 0.5, allowance 1,000 tokens, clip window 1,200 characters, short queries under 200 characters.
- **Store:** the same `data/eval-v2.db`. Each run's conversations carry its run id, so this run built its own conversations from scratch, and retrieval searches only the conversation it serves. The global memory, which only an operator edits, is empty.
- **Everything else as in v2 and the baseline:**
  - llama.cpp build b12835.
  - Qwen3.8-27B Q4_K_M on the RTX 3090 with 64K context.
  - Qwen3.5-4B worker and nomic-embed-text-v1.5 on the RTX 3070.
  - Compaction trigger 24,576 tokens, target 16,384.
  - Scripted turns at low thinking; questions at the profile's default (medium).
  - 2,500-token pastes.
  - The main model as judge, with LongMemEval's prompts.
  - The first 30 questions, taking the types in turn.
- **Duration:** 12:07 to 19:24, about 7 hours 15 minutes, for one profile's planted facts and LongMemEval-30.
- **Raw report:** `evals/reports/recall-20261202-120749.md` (gitignored). The conversations are in `data/eval-v2.db` (gitignored), next to the v2 run's (run id `20261202-024535`).

**Failures:** none. All 48 answers came back and were judged.

## Summary

All rows are the managed profile with medium thinking. The v1 baseline ran before retrieval existed.

| | v1 baseline | v2 (retrieval + lookup tool) | Retrieval only |
|---|---|---|---|
| **LongMemEval-30** | **10/30** | **28/30** | **23/30** |
| Planted facts | 14/18 | 15/18 | 18/18 |
| Empty answers (all on planted facts) | 1 of 48 | 3 of 48 | 0 of 48 |
| Snippets per LongMemEval answer | - | 7.8 | 8.0 |
| Snippets per answer, planted facts included | - | 6.6 | 5.9 |
| Lookups per answer | - | 0.02 (1 call, on a planted fact) | - |
| TTFT median, LongMemEval questions | not measured | 17.32 s | 23.35 s |
| TTFT median, planted turns | 2.95 s | 2.14 s | 2.09 s |
| Cache hit, turns 2+ | 85% | 81% | 83% |
| Thinking loops ended | 0/43 | 0/43 | 1/43 |

In every column, 48 is the 18 planted facts plus the 30 LongMemEval questions for this profile.

- **TTFT on LongMemEval questions is 6 s higher.** It's not clear why. Each question follows a compaction, so this median mostly measures a full reprocess of the prompt. Without the tool that prompt is a little shorter, not longer. The planted turns, which measure the same server, are the same in both runs. Read it as noise in a measure that has only these two runs behind it.
- **One thinking loop was ended,** on a scripted turn, not on an answer.

## LongMemEval

| Question type | v1 baseline | v2 | Retrieval only |
|---|---|---|---|
| single-session-user | 2/5 | 5/5 | 4/5 (abstention right) |
| single-session-assistant | 1/5 | 5/5 | 3/5 |
| single-session-preference | 3/5 | 4/5 | 2/5 |
| multi-session | 1/5 | 5/5 | 5/5 |
| knowledge-update | 1/5 | 4/5 (abstention missed) | 4/5 (abstention missed) |
| temporal-reasoning | 2/5 | 5/5 | 5/5 |
| **Overall** | **10/30** | **28/30** | **23/30** |

**Retrieval did the same work in both runs.** Snippet counts match question for question: 24 of 30 are identical, and the rest differ by one or two. In two of the new misses below, the snippets were byte for byte the ones v2 had.

**Both of v2's misses missed again:**
- **031748ae_abs:** the same abstention miss, the role the user never had.
- **09d032c9:** the same preference miss, generic battery tips without the power bank.

### The five new misses

None of them is a question v2 answered by calling the tool: v2 made no lookups on any LongMemEval question. So the tool can only have mattered through its definition in the prompt. Question by question:

- **18dcd5a5 (assistant): the answer was in front of the model.**
  - The question: how many mummies does the party face?
  - Both runs had the same snippets, which include "Mummies (4)".
  - v2 answered 4. This run said it didn't have the count and offered to design the encounter.
- **15745da0 (user): the fact was right; the arithmetic was judged wrong.**
  - The snippets were again identical, with "three months".
  - This run answered "three months at that point, so about three and a half months as of today". The judge expected "three months".
- **1903aded (assistant): v2's right answer didn't come from its prompt.**
  - The question asks for the 7th job in an earlier list.
  - Neither run's snippets, summary or core memory had "Transcriptionist". v2 named it, with the right 6th and 8th items, from nothing in its prompt: it rebuilt the list the way the original assistant wrote it.
  - This run said honestly that it couldn't see the list. Here, a lookup would have been the right move, and v2 didn't make it either.
- **06f04340 and 0a34ad58 (preference): judged on style, which varies between runs.**
  - The dinner answer builds on the user's home-grown peppers, basil and mint. The judge wanted the cherry tomatoes.
  - The Tokyo answer gives general tips, starting with a Suica card. The judge wanted tips built on the Suica card and TripIt app the user already had. The snippets don't mention TripIt in either run.
  - v2's answers to both were judged right.
  - Preference questions are the type that moved most between the baseline and v2 too.

So the gap is five answers. In each, retrieval brought the same memory and the model's reply differed. That is the variation the baseline write-up put at one to three questions, here larger. That one-to-three estimate was a guess, not a measurement: each configuration has run once. The tool's definition could make the model more willing to answer from snippets, but nothing in the traces shows it, and these runs can't separate that from sampling.

## Planted facts and empty answers

- **18/18,** with no empty answers. v2's managed profile had 15/18, and all three misses were empty answers after thinking, in the coding conversation.
- **The trace that mentioned the tool did not recur.** In v2, one empty trace mentioned the tool ("Need maybe no tool"). Here, the same three questions were answered in full.
- **This fits #52's guess that offering the tool makes empty answers more likely.** One run of 18 facts can't confirm it. Either way, main now continues an empty answer once after its thinking (#52), so on main an empty answer costs a retry round, not a wrong answer.

## Next

**What would change the recommendation:** a repeat of both profiles in one run (`--longmemeval-profiles qwen3.8-managed,qwen3.8-managed-retrieval`), on main with #52's retry. If the gap closes, the tool is dead weight, and turning it off simplifies the prompt. If it holds, the definition helps even when unused. That run is optional; nothing in this one calls for urgency.
