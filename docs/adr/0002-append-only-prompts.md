# Prompts are append-only between compactions

The main model (Qwen3.8-27B, a hybrid of SSM and attention layers) cannot rewind its cached state to an arbitrary point. Any change before the last cache checkpoint reprocesses from that checkpoint, or the whole prompt if there is none, and llama-server disables chunk-level cache reuse for this architecture. So within a managed conversation the prompt only grows at the end: thinking is kept in history (as Qwen3.8 intends), the summary and core memory at the start of the prompt change only at compaction, and anything that changes every turn goes at the end. This deliberately reverses the original research doc's advice to strip old thinking on every turn. The thinking level is also fixed per conversation unless a harness overrides it, because the chat template writes it into the system message.

## Consequences

- Global memory edits and thinking-level changes cost one full reprocess of each affected conversation.
- Retrieved snippets (v2) must go inside the final user message, not in a block before the history.
