# Runtime eval, 2026-11-28

First runs of `python -m evals.runtime` (ticket #12) on the target machine. The main model
was Qwen3.8-27B Q4_K_M on the RTX 3090 (llama.cpp b12835, CUDA 12.4 build, 64K context, one
slot, q8_0 KV cache). The worker and embeddings were on the RTX 3070. Only the
`qwen3.8-passthrough` profile exists yet. Each run replayed 12 scripted turns (a 6-turn coding
conversation and a 6-turn research one) at thinking level low (a 1,024-token budget), then the
verification checks, then the long generations. The raw reports are in `evals/reports/`
(gitignored).

## Summary

| Question | Answer | Effect on the design |
|---|---|---|
| Does a reply that hits the reasoning budget keep the next turn cached? | **No, with Qwen's documented nudge.** Fixed by reshaping the message. | Default budget message changed (see 1). |
| Cache hit on turns 2+ | 84% before the fix, **95%** after. Median TTFT is 0.23 s. | The append-only plan holds. About 1 turn in 12 still reprocesses the previous reply (see 2). |
| Does priming with `n_predict: 0` return a stray token? | **Yes, one token** (`"1"`). The prompt is still cached: the follow-up request processed only 4 of 1,686 tokens. | Priming works. Whoever primes must discard the token. |
| Does the stop-thinking control call write the budget message into the reasoning? | **Yes.** `reasoning_end` returns HTTP 200, thinking stops within about 40–60 characters, and the message appears in `reasoning_content`. | Confirms the governor's rule against logging "budget reached" after it has ended a loop itself. |
| When the budget runs out, is the message in `reasoning_content`? | **Yes** (and not in `content`). | Detecting "budget reached" from the reasoning text is valid. |
| Host RAM per context checkpoint | **163.2 MiB** (research estimated about 150). At 32 per slot that is about 5.1 GiB. | Fine on 96 GB, alongside the 24 GB prompt cache. |
| MTP decode speed | **77–80 tok/s with MTP** (draft acceptance 0.72–0.75) against **35.8 tok/s without**. | 2.2× faster. |
| MTP garbage output | 1 flagged run out of 16 long MTP generations (2,048 tokens each), with no excerpt captured. 0 of 8 on the rerun. 0 of 3 without MTP. | Inconclusive. `mtp` stays off. The eval now captures excerpts. |

## 1. A budget-forced end of thinking broke the next turn's cache

With Qwen's documented nudge (`"\n\nConsidering the limited time by the user, I have to give
the solution based on the thinking directly now.\n"`), **every turn after a budget hit
reprocessed the whole previous reply**. On coding turns 4 to 6 the hit rate was 43%, 63% and
66%, and time to first token was 1.5–2.2 s instead of 0.2 s. Turns that did not hit the budget
stayed at 92–98%.

There are two causes, found by comparing the generated tokens (from `logprobs`) with the
re-rendered history (from `/apply-template` and `/tokenize`):

- **Trailing newline.** The engine forces `\n</think>` after the message. So the model
  generated `now.` `\n` `\n` `</think>`. The Qwen3.8 template re-renders the trimmed reasoning
  followed by `\n</think>`, which gives `now.` `\n` `</think>`. With the trailing newline in
  the message, the next turn hit 67% of its cache; without it, 96%.
- **Leading `\n\n`.** The engine tokenizes the message on its own, but the next turn
  re-tokenizes the whole history. The tokenizer merges a leading `\n\n` with a newline or
  space that the reasoning was cut off at (`use\n`, `use.\n`, `use `, `use\n\n`, `\t`). That
  mismatched in 6 of 25 test endings. A **leading single space** mismatched in **0 of 25**,
  and 4 out of 4 budget-hit trials kept 97% of the next turn's cache.

**Change:** the default budget message is now `" Considering the limited time by the user, I
have to give the solution based on the thinking directly now."`. That is a leading space and
no trailing newline. The config loader strips trailing whitespace from any configured
message.

This refines the runtime-facts note on PR #28869 ("forces `\n</think>` ... so that forced
ends match the next render"). The forced `</think>` matches, but only if the message's own
edges tokenize the same in both places.

## 2. Remaining cache drops: the end of ordinary reasoning

After the fix, 1 of 10 later turns still dropped to 72%. The reply before it had **not** hit
the budget. The engine's log shows the common prefix ended about 210 tokens into that reply,
at about the length of its 711 characters of reasoning. So the divergence is at the
reasoning/`</think>` boundary of ordinary thinking. The likely cause is that the template
trims `reasoning_content`, so whitespace the model wrote before `</think>` is not
re-rendered. This is my reading of the log, not confirmed.

The cost is one reprocess of the previous reply. The engine restores the checkpoint at the
end of that reply's prompt, so it never falls back to a full re-prefill. Under the
passthrough profile the harness supplies the history, so the proxy cannot fix it there. The
managed profile (#7) builds its own prompts. It should keep each reply's reasoning exactly as
generated and check this case.

## 3. Numbers

Final run (MTP on, fixed budget message):

| Conversation | Turns 2–6 cache hit | Median TTFT |
|---|---|---|
| coding | 98%, 72%, 99%, 99%, 100% | 0.23 s |
| research | 92%, 94%, 97%, 98%, 98% | 0.23 s |

The governor intervened 2 times out of 12 turns, both "budget reached" at thinking level low.
No loops were detected.
