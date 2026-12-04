# The model is told its thinking level, not only held to it

This replaces ADR 0002's paragraph that kept `reasoning_effort` away from the engine, and its consequence that "moving between thinking budgets costs nothing".

Qwen3.8's chat template takes a `reasoning_effort` of `low`, `medium` or `xhigh`. It writes low's and xhigh's instructions into the system message and writes nothing for medium. Left unset, it falls back to `xhigh`. Because the proxy never sent one, every thinking request at every level began: "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives…" The governor then cut that thinking at 1,024, 4,096 or 12,288 tokens. A medium run on a hard prompt was cut while it was still weighing alternatives, as it had been told to, and answered from unfinished reasoning. Hosted vendors tell their models the budget rather than only cutting them off (`docs/research/thinking-budget-cutoff-handling.md`). So each thinking level now sends the template its own name for that level, in `chat_template_kwargs` (`[thinking.template_effort]`: low → `low`, medium → `medium`, high → `xhigh`). It goes into every request of a reply and every rendering of its prompt.

## Considered options

- **One fixed value for every level**, such as `medium`, which writes no text at all. A level change would then never touch the prompt, but low would lose its "keep your thinking brief" and high its "think carefully", leaving the budget alone to govern.
- **Keep sending nothing.** This is free for the cache, but every level is told xhigh's words and then cut short of them.

## Consequences

- A change of thinking level partway through a conversation rewrites the system message, so the next request reprocesses the whole prompt once. A level held for a conversation costs nothing. opencode picks the effort per session, so a change partway through is rare. Apart from a change of level, compaction is still the only time the stable start of the prompt changes (ADR 0002).
- The harness's own `reasoning_effort` is still consumed, not forwarded: the template refuses most of its values (`high` among them), and the governor picks the level from it.
- Recall measured before this change (v1, v2) ran with xhigh's text at every level, so later runs aren't strictly comparable with it. Their write-ups list it as a difference.
