# Retrieved snippets and lookups stay with their message until compaction

Retrieved snippets and the lookup tool's hidden calls and results are added by the proxy, not sent by the harness. On every later request the harness sends its history without them, and the proxy puts them back exactly as they were, beside the same message, until compaction folds that message away. Dropping them after one turn would change the prompt from that message on. Because of ADR 0002, that costs a near-full reprocess on the next turn. They are stored beside their message, not in it, so the transcript stays a word-for-word record of what the harness and model said.

## Considered options

- **Show additions for one turn only.** The prompt stays smaller, but almost every turn after a retrieval would pay a full reprocess.
- **Write additions into the transcript.** Simpler storage, but the transcript would stop being what was said, and later searches would find snippets of snippets.

## Consequences

- Additions count toward the compaction trigger, so a conversation that retrieves often compacts sooner. This is why retrieval adds at most about 1,000 tokens per turn.
- Compaction leaves additions out of what the worker folds. They are copies of transcript that was already folded once, and folding them again would give that text twice the weight. They go away with their message, and the transcript can still bring them back.
- Retrieval skips messages that are already in view or that an addition still in view already brought back.
- A branch's copies of its parent's messages carry their additions along, so its prompt matches the parent's up to the branch point and the host-RAM cache can reuse it.
