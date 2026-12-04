# Caveat budget message, 2026-12-04: the answer doesn't note what it didn't verify

Ticket #63 tried a budget message that asks the answer to say what the cut thinking left unchecked. The current message is Qwen's own wording. The candidate adds a clause to the end of it:

- **Current:** `" Considering the limited time by the user, I have to give the solution based on the thinking directly now."`
- **Candidate:** `" Considering the limited time by the user, I have to give the solution based on the thinking directly now, and note briefly anything I did not get to verify."`

Both keep the leading space and have no trailing newline, as `localllmax.toml`'s cache rule requires. The governor found the candidate in the reasoning on every cut (test: `test_reaching_the_budget_is_logged_when_the_reasoning_holds_a_configured_budget_message`, and the five `thinking budget reached` lines of the candidate arm).

**Verdict: don't ship the candidate. It produced no caveat in 5 of 5 cut answers.** Each run's thinking was cut partway through deciding the air/rail split, so each had something real to name. Instead, the answers ended with "✓ verified" checklists, as the current arm's did. The candidate did no measurable harm either. The answers' quality matched the current arm's. On the planted-facts recall eval it recalled 54 of 54 facts, against #62's 53, within #62's noise. It changes nothing either way, so the default stays Qwen's wording.

## Differences between the arms

- **Config:** `eval-v2.toml` (current) and `eval-v2-caveat.toml` (candidate). The candidate differs in two lines only: `budget_message`, and `[store] path = "data/eval-v2-caveat.db"`, so its conversations stay out of #62's store. The benchmark runs under `qwen3.8-passthrough`, which doesn't read the store, so only the message differs there.
- **Commit:** `8a708b1` for both arms and for the recall eval. It is this branch, which adds the benchmark and the candidate config. Its `src/` is identical to main's (`3ecec42`).
- **Commands:** the benchmark arms ran one after the other, each starting its own `up`:
  - `python -m evals.at_commit 8a708b1 --config eval-v2.toml benchmark --runs 5`, 12:29 to 13:02.
  - `python -m evals.at_commit 8a708b1 --config eval-v2-caveat.toml benchmark --runs 5`, 13:02 to 13:40.
  - The benchmark's defaults: `evals/prompts/hydropulse-launch.md`, `qwen3.8-passthrough`, `reasoning_effort` medium (4,096-token budget, 200-token wait for a line end), streamed.
- **Prompt:** the logistics prompt the ticket names, committed as `evals/prompts/hydropulse-launch.md`. It is the second user message of conversation `c-105229fd87604ac1` (seq 5), not the first as the ticket says. It is sent alone, with no system message or history.
- **Raw reports:** `evals/reports/benchmark-20261204-130253.md` (current) and `evals/reports/benchmark-20261204-134044.md` (candidate). Each holds every run's full thinking and answer. Both are committed with this write-up, because its judgements are read from them.
- **Logs:** budget cuts come from each arm's `up` log, and timings from its eval output. All are gitignored:
  - `logs/caveat-63-current-up.log` and `logs/caveat-63-current.out`;
  - `logs/caveat-63-candidate-up.log` and `logs/caveat-63-candidate.out`.
- **An abandoned first attempt:** at 00:30 a current arm was started at `b3291a1`, before #62's run. It was stopped right after the proxy came up, because #62 had to run first. Nothing from it is used here. Its only output is `logs/caveat-bench-current.out`.
- **Engines, models, hardware:** as in #62. The same build (b12835), models and flags; nothing else on the GPUs.

## Benchmark

| | Current | Candidate |
|---|---|---|
| Runs cut by the budget | 5/5, all at a line end | 5/5, all at a line end |
| Answers with a caveat | 0/5 | **0/5** |
| Total time per run, median (range) | 388 s (289–533) | 388 s (322–588) |
| Thinking, median chars | 11,661 | 12,488 |
| Answer, median chars (range) | 23,436 (17,574–39,646) | 22,404 (17,909–40,704) |
| CFO email within 120–150 words (counted here) | 5/5 (125–132) | 5/5 (138–150; run 1 exactly 150) |
| Retail update free of customs, port and budget | 5/5 | 5/5 |
| Banned words quoted in a self-check | 4/5 | 3/5 |
| "Risk Mitigation" column header | 4/5 | 4/5 |
| Answer lines that think aloud ("Let me…", "Wait", "Actually,", "Hmm"), runs 1–5 | 1, 5, 3, 16, 1 | 0, 10, 1, 15, 1 |

Five runs an arm can't resolve small differences. Everything below the caveat row is treated as variance.

TTFT is left out: the first run of each arm reads the prompt cold (0.70 and 0.84 s), and the rest hit the cache (0.16–0.25 s).

### Caveats: none

No candidate answer notes anything it didn't verify. The search covered every answer for wording such as "not verified", "did not get to verify", "to be confirmed", "caveat" and "limitation", and read each answer's opening and close. The single hit was a schedule row ("If clearance not confirmed by…").

The answers end the opposite way, asserting verification:
- Run 1: "*All figures in this communication … match the Phase 2 allocation plan exactly.*"
- Run 3: a compliance table, "Phase 4 numbers match Phase 2 exactly | ✅ Verified line-by-line".
- Run 5: "*Every figure in Phase 4 cross-references the Phase 2 allocation … No banned terms appear in this document.*"

The current arm closes the same way (run 3: "✓ (verified – none appear)").

### What the thinking really left unchecked

Every run in both arms was cut while still choosing the freight plan. Each cut landed partway through a line:

| Candidate run | Where the thinking stopped | What the answer used |
|---|---|---|
| 1 | Weighing "Option C: smaller air portion", at "Cost" | 3,000 air / 9,500 rail |
| 2 | Just after settling on 2,000 air / 10,500 rail, at "Hmm" | 3,000 air / 9,500 rail |
| 3 | Totalling 2,000 air / 13,000 rail | 2,500 air / 12,500 rail |
| 4 | Redoing the costs for 12,500 units, having just decided not to move all 15,000 | 2,000 air / 10,500 rail |
| 5 | Choosing where to hold the DTC overflow (a 3PL) | 3,000 air / 9,500 rail |

So in every run the split, and the warehouse and timeline checks on it, were finished in the answer, unchecked by the thinking. A caveat would have had a true thing to name. In runs 2 and 3, the answer used a different split from the last one the thinking reached.

The answers did that checking in the open instead:
- Run 1 has "Step 8 – Warehouse Space Verification" and then "Step 8 (Revised)".
- Runs 2 and 4 recount the CFO email word by word and redraft Phase 4.

The current arm's answers do the same: its runs 2 and 3 recount and rewrite the CFO email, and its run 4 redrafts Phase 4.

### Quality: no change

**Over-hedging:** none. There was no hedging at all.

**Quality, on the checks above, matched between arms:**
- **The CFO email:** all ten final emails are within 120–150 words, counted here from greeting to sign-off. Candidate run 1 has exactly 150. The prompt says "strictly between 120 and 150", so that one is borderline. One borderline email in five is within variance. Their arithmetic is right: units × rate, the total, and the reserve against $25,000.
- **The retail update:** none of the ten letters mentions customs, the port or the budget. Those words appear only in the model's own compliance notes around the letters.
- **The same faults in both arms:**
  - Quoting the banned list in a self-check, which breaks "anywhere in your entire response".
  - Keeping the prompt's own "Risk Mitigation" column. The prompt bans "mitigate", not "mitigation", so this is arguable.
  - Thinking aloud inside the answer.

These are the model's habits at medium on this prompt, not the message's doing.

**Not checked:** every figure across all four phases of all ten answers. The ticket's original complaint was contradictory figures. These answers mostly reconciled them in the open, but this write-up doesn't certify that each one is fully consistent.

## Recall eval

Planted facts only, compared with #62's baseline (`recall-eval-2026-12-04.md`, The new baseline).

**Why no LongMemEval:** the maintainer chose to run planted facts only (`--longmemeval 0`, 46 minutes instead of about 8 hours). In #62's run, no LongMemEval question reached its medium budget. The budget message never reached those answers, so a LongMemEval run would mostly re-measure run-to-run variation. This was recorded on #63.

**The run:**
- **Command:** `python -m evals.at_commit 8a708b1 --config eval-v2-caveat.toml recall --profiles qwen3.8-managed,qwen3.8-fast,qwen3.8-passthrough --longmemeval 0`, 13:41 to 14:27. Apart from `--longmemeval 0`, these are #62's arguments.
- **Against #62, it differs in:**
  - the commit (`8a708b1` against `ac21211`; `src/` is identical in both);
  - the config's `budget_message` and store;
  - the skipped LongMemEval.
- **Report:** `evals/reports/recall-20261204-134143.md`, committed with this write-up.
- **Logs:** `logs/caveat-63-recall-up.log` (cuts, compactions) and `logs/caveat-63-recall.out` (gitignored).

| | #62 baseline | Candidate | Treated as |
|---|---|---|---|
| Planted facts (managed / fast / passthrough) | 18/18 / 18/18 / 17/18 | 18/18 / 18/18 / 18/18 | variance: one fact |
| Empty answers | 0 on every profile | 0 on every profile | |
| Budget cuts | 2, both at low and at a line end (managed 1, passthrough 1) | 6, all at low and at a line end (managed 3, passthrough 3) | variance (below) |
| TTFT median, planted turns (managed / fast / passthrough) | 2.23 / 2.22 / 2.00 s | 2.22 / 2.05 / 2.12 s | variance |
| Cache hit, turns 2+ (managed / fast / passthrough) | 82% / 85% / 89% | 77% / 82% / 92% | variance (below) |
| Thinking loops ended | 0/43 per profile | 0/43 per profile | |
| Snippets per answer, fast | 4.7 | 5.4 | variance |
| Facts in view / 1 / 2+ compactions (managed; fast) | 4 / 4 / 10; 4 / 2 / 12 | 4 / 2 / 12; 4 / 4 / 10 | where compactions fell |

Managed's snippets per answer are left out: #62's figure (6.7) averages over its LongMemEval questions too.

**No regression.** Every planted fact was recalled, on every profile.

**Budget cuts, 2 to 6:** the message can't cause a cut. It is inserted only once a turn has reached its budget. So the extra cuts are variation in how long the scripted low turns think. v2 had 16.

**Managed's cache hits, 82% to 77%:** this is the largest move in the table. No mechanism ties it to the message, and passthrough moved 3 points the other way. It is treated as variance, and the verdict doesn't rest on it.

**The cut turns' answers:** managed stores its answers, so its three cut turns can be read in `data/eval-v2-caveat.db` (conversation `c-003ab3b7d7e14170`, seqs 20, 32 and 42).
- **Seqs 32 and 42 flag something to check.** Seq 32 lists "What to verify directly (I can't confirm these from here)". Seq 42 notes that co-authorship may not be allowed. In both, the thinking had planned the flag *before* the cut: "So I'll answer from knowledge and clearly flag what to verify", and "1. Brief note: … confirm co-authorship is allowed". These come from the thinking, not from the message.
- **Seq 20 flags nothing.** Its thinking was cut while totalling a section-by-section word budget.

So these three add no case of the message producing a caveat. Passthrough doesn't store its answers, so its three cut turns can't be read.

## Recommendation

**Keep Qwen's wording. Close #63 without changing `localllmax.toml`.**

The candidate asks for a behaviour the model didn't show in any of its chances: five benchmark answers, and three cut recall turns whose answers could be read. The wording sits at the end of the thinking, which then closes. The answer that follows runs to 18,000–41,000 characters and follows the prompt's own structure, and nothing in it acted on the request.

The README and `localllmax.toml` are unchanged, as the ticket asks when the wording doesn't ship.

**If the maintainer wants to try once more:** a wording that tells the answer *where* to put the note (for example "…and start my answer with one line on anything I did not get to verify") is the obvious next candidate. This is untested. The benchmark is now a one-command replay (see README, "Benchmark prompts"), so one more pair of arms costs about 70 minutes.

## Aside: the line-end cut lands a token or two late

The proxy logged `cut=line_end` for all ten benchmark cuts. Yet in eight of the ten, the budget message starts one or two words into a new line, not right at the line end:
- current: "But Considering…", "Let Considering…", "I Considering…";
- candidate: "- Cost Considering…", "Hmm Considering…".

The other two (current runs 2 and 3) start after a line's first character, `"` or `- `.

The proxy asks the engine to end the thinking when it sees the line end (#61). The engine keeps generating while that request travels, so a token or two more lands first. This is likely why, though not confirmed.

The message still reads as a sentence, and the governor still detects it. But #61's aim, a cut that doesn't split a thought, is only nearly met. It is a candidate for its own ticket.
