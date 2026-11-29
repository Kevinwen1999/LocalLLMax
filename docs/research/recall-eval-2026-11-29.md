# Recall eval, 2026-11-29

First full run of `python -m evals.recall` (ticket #13) on the target machine:

- **Main model:** Qwen3.8-27B Q4_K_M on the RTX 3090 (64K context).
- **Worker:** Qwen3.5-4B Q6_K on the RTX 3070 (16K context). It writes the summaries and core memory.
- **Compaction:** the defaults, a 24,576-token trigger and a 16,384-token target.
- **Settings:** filler pastes of 2,500 tokens; scripted turns at thinking level low; questions at each profile's default (managed: medium, fast: off, passthrough: medium).
- **Raw report:** `evals/reports/recall-20261129-003349.md` (gitignored). The run took about two hours.
- **Inspection:** the eval's conversations are in `data/eval.db` (gitignored), readable through the admin API under the same config.

## Summary

| Question | Answer | Effect on the design |
|---|---|---|
| Do planted facts survive compaction? | **Yes.** fast 18/18, managed 17/18, passthrough (no compaction) 18/18. Facts that went through 3 compactions scored 10/10 on both managed profiles. | The summary plus core memory carries short, salient facts well. The planted conversations are too easy to separate the profiles (see 1). |
| Updated and retracted facts | All updated facts right (4/4). Retracted 3/4; the one miss reads as a judge false negative (see 1). | The add/update/delete design works at this scale. |
| LongMemEval (6 questions, one per type, about 125K tokens of history each, 6–8 compactions) | **2/6** (single-session-user and single-session-preference right). | This is where memory loses information (see 2). It is what v2's retrieval and recall tool should target. |
| Cache hit, turns 2+ | passthrough 93%, fast 87%, managed 84%. | Each compaction costs one full reprocess, as ADR 0002 expects. |
| TTFT median | fast 2.5 s, managed 3.0 s, passthrough 3.1 s. These are mostly filler turns, each processing a 2,500-token paste. | — |
| Thinking loops ended | 0 of 129 turns. | — |

## 1. Planted facts

The planted conversations plant 9 facts each:

- **Early facts** (name, decision, constraint, number, identifier) went through 3 compactions.
- **Updated and retracted facts** went through 1.
- **One fact midway through the later pastes, plus the last one,** were still in view when asked about.

Every bucket scored at or near 100%, on both managed profiles and on the passthrough baseline. The fast profile, with thinking off, did as well as managed.

The one miss was managed's answer to the retracted metrics endpoint: "No. The service currently does not expose a Prometheus metrics endpoint; that instrumentation was deferred to a later milestone." That is what the user said ("we'll do metrics much later"). The judge marked it wrong because the expected answer said "dropped". So this is a judge disagreement, not a memory loss.

**Takeaway:** facts stated plainly in a short user message are easy for the worker to keep. To tell the profiles apart, the planted conversations need harder facts:

- facts mentioned in passing inside long messages;
- facts the assistant stated, not the user;
- counts spread over several turns;
- more of them.

## 2. LongMemEval

| Question type | Result | What the memory held |
|---|---|---|
| single-session-user | right | — |
| single-session-preference | right | — |
| single-session-assistant | **wrong**: "we actually never discussed binaural beats" | Neither the summary nor core memory, in any of the 6 snapshots, mentions binaural beats. A detail the *assistant* gave (a study with 38 subjects) was folded away. |
| multi-session | **wrong**: "that topic wasn't part of our conversation" | Core memory has two of the doctor's appointments as separate facts (an EMG with Dr. Johnson, physical therapy from Dr. Thompson), but nothing ties them to March. The model didn't count across them. |
| knowledge-update | **wrong**: answered with the total (42) instead of the new additions (25) | Core memory had collapsed to **one fact**: "the collection now totals 42 postcards". The worker had deleted or overwritten the rest. |
| temporal-reasoning | **wrong**: worked out 51 days from dates it inferred | The dates of the sessions involved weren't kept accurately enough. |

What the memory looked like at the end:

- **Summaries:** 8,600–9,600 characters on two of the questions, against the prompt's "at most about 400 words".
- **Core memory:** 38–40 facts, against "at most about 20".
- **Postcard question:** core memory shrank to 1 fact.

The 4B worker doesn't follow the size limits. It loses details that only the assistant stated. It sometimes wipes core memory.

## What to tune next

These are pointers for later work, not done here.

- **Worker instructions:**
  - have the worker keep assistant-provided specifics (studies, numbers, recommendations);
  - keep dates with events, as LongMemEval's temporal questions need them;
  - enforce the size limits in code, as the instructions alone don't hold.
- **Core memory guard:** refuse a fold that deletes most of core memory at once (the postcard case), or have such changes confirmed by a second pass.
- **`MAX_CHARS_PER_MESSAGE`** (4,000 characters in the summarizer's input): long assistant answers are cut, which may be how the binaural study was lost.
- **Harder planted facts,** as in section 1, and a bigger LongMemEval subset (`--longmemeval 30` or more) before comparing settings. Six questions are only a smoke test of the benchmark.
- **v2 retrieval over the transcript** would answer the "never discussed" misses: the transcript still has every word.
