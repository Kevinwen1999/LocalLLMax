# One embedding per transcript message, averaged over chunks

Every transcript message gets exactly one embedding, so the BLOB beside the message and the sqlite-vec row keyed by it each hold one vector. The text embedded is what the message says, its text and its tool calls, without its thinking. Thinking is long, and it would pull the vector away from what was actually said; the full-text index still covers it. The text is embedded as a document, with nomic-embed-text v1.5's `search_document: ` prefix, so v2 retrieval only embeds its queries (with `search_query: `) and never re-embeds what is stored.

A message longer than the embedding model's context is split into chunks of at most 2,000 characters, broken at whitespace where possible, and each chunk is embedded separately. The message's embedding is the average of its chunks' vectors, weighted by chunk length and scaled back to unit length. 2,000 characters always fits the embeddings server's 2,048-token context with the prefix, because nomic's WordPiece tokenizer never gives more tokens than characters (2,000 CJK characters, the worst case, came to 2,007 tokens on the real server). Counting tokens through the server first would cost a round trip per message, and character counts are exact enough with that bound. The bound also needs the server's ubatch to hold a whole chunk, which is why `localllmax.toml` sets `--ubatch-size 2048`.

## Considered options

- **Truncate to the first chunk.** Simple, but a long tool result or paste would be represented only by its opening.
- **One vector per chunk.** Better recall inside long pastes, but a message would no longer have one vector beside it, and v2 would need chunk-to-message bookkeeping. If v2 finds the averaged vectors too blurry for long messages, it can add a chunk table then, rebuilt from the transcript.

## Consequences

- A long message's embedding is a blend: a query that matches one part of it scores lower than it would against that part alone.
- A branch's copies of its parent's messages carry the parent's embeddings along instead of being embedded again.
- If the server fails a message anyway (a smaller ubatch, say), that message stays unembedded and is retried after each turn; the others in its batch are embedded one by one, so it holds none of them up.
- Changing the embedding model, or its dimensions (768), means clearing the BLOBs and the sqlite-vec table and letting the background job embed everything again.
