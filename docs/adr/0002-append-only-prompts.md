# Prompts are append-only between compactions

The main model (Qwen3.8-27B, a hybrid of SSM and attention layers) cannot rewind its cached state to an arbitrary point. Any change before the last cache checkpoint reprocesses from that checkpoint, or the whole prompt if there is none, and llama-server disables chunk-level cache reuse for this architecture. So within a managed conversation the prompt only grows at the end: thinking is kept in history (as Qwen3.8 intends), the summary and core memory at the start of the prompt change only at compaction, and anything that changes every turn goes at the end. This deliberately reverses the original research doc's advice to strip old thinking on every turn.

The chat template writes `reasoning_effort` into the system message, so the proxy never forwards it. *(Replaced by ADR 0009: each thinking level now sends the template its own `reasoning_effort`, and a change of level reprocesses the prompt once.)* On the Messages API the same goes for `thinking` and `output_config.effort`, which llama-server would turn into its own budget or `reasoning_effort`. Thinking levels travel as llama-server's reasoning budget instead, which leaves the prompt untouched. Switching thinking on or off still changes the rendered prompt (`enable_thinking`), so whether a conversation thinks stays fixed unless a harness overrides it.

## Consequences

- Global memory edits, and switching a conversation's thinking on or off, cost one full reprocess of each affected conversation. Moving between thinking budgets costs nothing. *(Replaced by ADR 0009: moving between thinking levels now costs one full reprocess too.)*
- Retrieved snippets (v2) must go inside the final user message, not in a block before the history.
