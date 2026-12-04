# Recall eval, 2026-12-04: the baseline after the effort text and the line-end cut

This is the run that sets the new recall baseline (ticket #62). It ran after both #60 (the model is told its thinking level) and #61 (a stream's thinking ends at a line end) merged. It uses v2's profiles and settings, so it compares with the v2 acceptance run of 2026-12-02 (`recall-eval-2026-12-02.md`). Later trials are judged against it, the caveat wording of #63 first.

**Verdict: recall is unchanged within run-to-run variation. Two moves are real, and both come from #60:**
- **Budget cuts fell from 16 to 2.** Every cut, in both runs, was on a scripted turn at the low level. Low turns are now told to keep their thinking brief.
- **The median TTFT of a LongMemEval question fell from 17.3 s to 9.9 s.** The question no longer reprocesses its whole prompt when no compaction came before it.

## Differences from v2

- **Commit:** `ac21211` (main, after PR #65), against v2's `2e425ba`. The working tree was clean. The changes in between that reach this run:
  - **#60, the effort text** (`68a9c7f`, `23a6df0`): the chat template is told each thinking level's `reasoning_effort`. Low gets `low` ("keep your thinking brief"), medium gets `medium` (no instruction), high gets `xhigh`. In v2 the governor named no effort, so the template wrote xhigh's text ("think carefully… consider plausible alternatives") at every level with thinking on. That covered the scripted turns (low) and the questions (medium). Turns with thinking off get no text in either run.
  - **#61, the line-end cut** (`80eee57`, `1f4bd11`): once the reasoning budget is spent, the proxy ends a streamed reply's thinking at the first line end. The engine waits up to 200 tokens past the budget for one. In v2 the engine cut exactly at the budget. The eval streams every request.
  - **#52, the answer retry** (`e70d737`, `60c8c77`, ADR 0008): an empty answer is continued once after its thinking. It never fired in this run (see Empty answers).
  - **No effect on what the run does:**
    - #57 adds report columns (`101590a`, `61f8a3d`): empty answers per profile, and each answer's TTFT.
    - #53 committed the eval configs and added `evals.at_commit` (`d219e4a`, `b4307ac`).
    - The rest are write-ups.
- **Command:** `python -m evals.at_commit ac21211 --config eval-v2.toml recall --profiles qwen3.8-managed,qwen3.8-fast,qwen3.8-passthrough --longmemeval 30`.
  - The eval's own arguments are v2's.
  - v2 ran `python -u -m evals.recall` directly from its branch. This run went through `evals.at_commit`: a temporary worktree at the commit, which starts its own `up` and copies the report back.
  - The report gives the config's absolute path, because `at_commit` passes it that way.
- **Config:** the same `eval-v2.toml`, unchanged since it was committed in `d219e4a`.
  - It has a `qwen3.8-managed-retrieval` profile, added for #53, which this run doesn't use.
  - Its `[thinking]` sets neither `template_effort` nor `line_end_wait_tokens`, so the code's defaults apply: the `template_effort` table above and a 200-token wait. These are the same as in `localllmax.toml`.
- **Store:** the same `data/eval-v2.db`.
  - It also holds v2's conversations, the retrieval-only run's and the interrupted attempt's (below).
  - Each run's conversations carry its run id (here `20261204-034746`), and retrieval searches only the conversation it serves.
  - The global memory, which only an operator edits, is empty.
- **An interrupted first attempt:** the same command and commit, from 00:31.
  - The machine shut down at 03:43, after the planted facts and 9 of the 30 LongMemEval questions.
  - The eval holds its answers in memory until the end, so nothing could be kept, and the run was restarted from scratch at 03:47.
  - Nothing from the first attempt is in this report. Its output is in `logs/recall-62-run-interrupted.out` (gitignored).
- **Engines, models, hardware:** as in v2.
  - The same config gives the same build (b12835), models and flags.
  - Each run started its own engines, on a machine with nothing else on the GPUs.
- **Duration:** 03:47 to 11:50, about 8 hours 3 minutes. v2 took 7 hours 20 minutes.
  - **Planted facts:** 41 minutes in both runs.
  - **LongMemEval and judging:** 44 minutes longer.
  - **The main model did less work:** managed generated 42,865 tokens against v2's 50,681, and processed 7.92M prompt tokens against 8.28M.
  - **The worker did more:** 1,421 requests against 1,376, and 32 second folds against 25.
  - **Cause, not confirmed:** compaction's code is unchanged, so the likely cause is variation in the worker's sampled output.
- **Raw report:** `evals/reports/recall-20261204-034746.md`. Unlike the earlier runs' reports, it is committed, as #62 asks. v2's is `evals/reports/recall-20261202-024535.md` (gitignored). Its report has no empty-answer or per-answer TTFT columns, so v2's empty answers come from its write-up.
- **Logs:** the budget cuts, token totals, compaction counts and the question-by-question cache figures below come from each run's `up` log. That log holds the proxy's log lines, including its usage lines.
  - This run's log is `logs/recall-20261204-034746-up.log`, copied from `logs/up-at-commit.log`, which the next `at_commit` run overwrites. Its eval output is `logs/recall-20261204-034746-run.out`.
  - v2's are `logs/eval-v2-up.out` and `logs/eval-v2-run.out`.
  - All are gitignored.
- **Fact placement:** where compactions fall depends on the worker's sampled output, so the planted facts sat at different depths in each run (table below).

## Summary

| | v2 | This run | Treated as |
|---|---|---|---|
| **LongMemEval-30, qwen3.8-managed** | **28/30 (93%)** | **26/30 (87%)** | variance |
| Planted facts, qwen3.8-managed | 15/18 | 18/18 | variance: v2's three misses were its empty answers, so every answer written was right in both runs |
| Planted facts, qwen3.8-fast | 18/18 | 18/18 | |
| Planted facts, qwen3.8-passthrough | 17/18 | 17/18 | |
| Empty answers (managed / fast / passthrough) | 3/48 / 0/18 / 0/18 | 0/48 / 0/18 / 0/18 | variance |
| Budget cuts ("thinking budget reached") | 16, all at low (managed 7, passthrough 9) | 2, both at low and at a line end (managed 1, passthrough 1) | **real, #60** |
| TTFT median, LongMemEval questions, managed | 17.32 s | 9.85 s | **real, #60** |
| TTFT median, planted turns (managed / fast / passthrough) | 2.14 / 2.01 / 2.04 s | 2.23 / 2.22 / 2.00 s | variance |
| Cache hit, turns 2+ (managed / fast / passthrough) | 81% / 85% / 92% | 82% / 85% / 89% | variance |
| Thinking loops ended | 0/43 per profile | 0/43 per profile | |
| Snippets per answer (managed / fast) | 6.6 / 3.4 | 6.7 / 4.7 | variance |

Both are single runs, judged by the model under test. **Failures:** none. All 84 answers came back and were judged, and the largest managed prompt was 34,604 tokens against a 64K context.

## What moved, and why

### Budget cuts: 16 to 2 (real)

All 18 cuts across both runs were on scripted turns, which think at the low level (1,024 tokens). No question reached the medium budget (4,096) in either run.

**Why #60:** v2 told low turns xhigh's words. This run tells them to keep their thinking brief, and they think less.
- **The evidence is the count and the mechanism.** Eight times fewer cuts, on the only turns whose instruction changed.
- **Total generated tokens don't count as evidence.** They fell on the two profiles whose scripted turns think (passthrough −10%, managed −15%). But fast, whose thinking is off and which #60 doesn't touch, rose 18%. Moves that size are within this run's variation.
- **Not #61:** the line-end cut moves where a cut lands, but every reply that thinks past the budget is still cut.

**The line-end cut:** both cuts came at a line end (`cut=line_end`), and the engine's own cut was never needed. Two cuts say little more about #61.

### LongMemEval question TTFT: 17.3 s to 9.9 s (real)

**The cause is the prompt's start:**
- **The history and the question run at different levels.** The eval feeds each question's history in pieces with `reasoning_effort: "none"`, thinking off, then asks the question at the profile's level, medium.
- **In v2 the starts differed.** The question's template wrote xhigh's instruction at the very start of the prompt, which the pieces never had. So the question reprocessed its whole prompt, about 20K tokens, every time.
- **Now they match.** Medium writes no instruction, so off and medium render the same start. The question reuses the cache unless a compaction came between the last piece and the question.

From the proxy's usage lines, each question paired with the request before it:

| | v2 | This run |
|---|---|---|
| Questions right after a compaction (full reprocess either way) | 12 | 11 |
| Questions with no compaction before them | 18, all reprocessed in full | 19, of which 18 reused the whole previous prompt and one only its first 1,443 tokens |
| Median prompt processed for a question | 20,370 tokens | 1,144 tokens |

**This holds beyond the eval.** ADR 0009 says a change of level partway through a conversation reprocesses the whole prompt once. That remains true for low and high, whose level names write an instruction into the template. Between off and medium nothing is written, so a harness that moves between them keeps its cache.

### Empty answers: 3 to 0 (variance)

**v2:** managed had three empty answers, on three planted coding questions asked one after another. They were managed's only planted misses.

**This run:**
- **None:** no reply ended with thinking and no text.
- **The retry stayed idle:** the proxy logged no answer retry, so this run doesn't test #52.
- **The fault is too rare to credit anything:** it was 1 in 84 answers in the v1 baseline and 3 in 84 in v2. One run can't credit the drop to #60.

### Recall (variance)

**LongMemEval, 28 → 26:**
- **Repeated from v2:** `031748ae_abs` (an abstention question answered from the role the user did have) and `09d032c9` (general battery tips that ignore the user's power bank).
- **New, and borderline:** in both, the model recalled the fact, and the judge marked the framing wrong.
  - **`0bc8ad93` (temporal reasoning):** "Did I visit [the museum two months ago] with a friend?" The answer names the right visit and says no friend was mentioned. It then lists the other museum visits, one of them with a friend.
  - **`15745da0` (single-session user):** "How long have I been collecting vintage cameras?" The answer says three months as of May 21, then extrapolates to "just over three and a half months" by the question's date. The expected answer is three months.
- **Within noise:** the earlier write-ups put run-to-run noise at one to three questions. Neither new miss is a recall failure.

**Planted facts:**
- **Passthrough's one miss moved:** in v2 it was a judge disagreement on the constraint. Here it is the retracted fact: "No. You asked to drop it earlier", where the expected answer adds that metrics come much later.
- **Managed's three v2 misses** were its empty answers (above). The noise threshold for planted facts (one fact; see The new baseline) is for answers the model wrote. Empty answers are counted on their own line.
- **The facts sat at different compaction depths:**

| Facts by compactions gone through | v2: in view / 1 / 2+ | This run: in view / 1 / 2+ |
|---|---|---|
| qwen3.8-managed | 3 / 3 / 12 | 4 / 4 / 10 |
| qwen3.8-fast | 4 / 4 / 10 | 4 / 2 / 12 |

  - Retrieval is unchanged between the commits.
  - Fast's snippets per answer rose (3.4 → 4.7) with more of its facts out of view. Managed's held (6.6 → 6.7).
  - v2's three empty answers were among managed's facts at 2+ compactions, where v2 had two more facts than this run. All are variance.

### Compaction

| | v2 | This run |
|---|---|---|
| Compactions | 254 | 249 |
| Needed a second fold | 25 | 32 |
| Safety valve (taken out of view without folding) | 5 (2.0%) | 9 (3.6%) |
| Largest managed prompt | 35,795 tokens | 34,604 tokens |

Both columns are counted the same way, from each run's `up` log. That log includes a compaction that finished just after v2's eval ended, so v2's write-up gave 253 compactions. Its largest prompt was 35,446, measured another way.

Compaction is unchanged between the commits, so these moves are variance in the worker's output (see Duration).

## The new baseline

Later trials compare with this run: `ac21211`, `eval-v2.toml`, the command above, report `evals/reports/recall-20261204-034746.md`. The table repeats the summary's figures, for citing on their own.

| Measure | Baseline |
|---|---|
| LongMemEval-30, qwen3.8-managed | 26/30 (87%) |
| Planted facts (managed / fast / passthrough) | 18/18 / 18/18 / 17/18 |
| Empty answers | 0 on every profile |
| Budget cuts | 2, both at low on scripted turns, both at a line end |
| Thinking loops ended | 0/43 per profile |
| TTFT median, planted turns (managed / fast / passthrough) | 2.23 / 2.22 / 2.00 s |
| TTFT median, LongMemEval questions | 9.85 s |
| Cache hit, turns 2+ (managed / fast / passthrough) | 82% / 85% / 89% |

**Noise:** treat a move of one to three LongMemEval questions, or one planted fact among the answers written, as noise. A run of 30 can't resolve a smaller effect.

## Next

- **#63's caveat wording.** The budget message only reaches a reply whose thinking was cut, and this eval now cuts two scripted turns a run. Its recall eval can therefore show only a regression in those turns, or a gross one elsewhere. The benchmark prompt #63 commits, which a medium budget does cut, is where the wording will show.
- **ADR 0009's cost note** could say that off and medium share a prompt start, so moving between them keeps the cache. Its decision stands.
