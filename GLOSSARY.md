# LocalLLMax

A shared endpoint, compatible with OpenAI's and Anthropic's APIs, that lets several harnesses hold long coding and research conversations with a local model whose working window is kept small.

## Language

**Harness**:
Any client program that sends requests to the proxy, such as a chat UI, a coding agent, or a script.
_Avoid_: client, app, front-end

**Profile**:
The named set of behaviours the proxy applies to a harness's requests. Every request runs under exactly one profile.
_Avoid_: mode, preset, config

**Managed profile**:
A profile in which the proxy, not the harness, decides which parts of a conversation reach the model on each turn.
_Avoid_: memory mode, smart mode

**Passthrough profile**:
A profile in which the conversation reaches the model exactly as the harness sent it, apart from thinking control. Meant for harnesses that manage their own context.
_Avoid_: raw mode, direct mode

**Generation slot**:
The main server's one place for a generation in progress, shared by every harness and profile. A request that arrives while another reply holds it queues until that reply ends.
_Avoid_: lock, queue (for the slot itself), parallel slot

## Conversations and memory

**Conversation**:
An ordered history of messages that the proxy recognises as continuing across requests, whether from a harness-supplied ID or because one request's messages extend another's.
_Avoid_: chat, session, thread

**Branch**:
A new conversation that shares an earlier conversation's history up to some message and then differs, as when a harness edits or regenerates an earlier message. Sharing only the system prompt doesn't make a branch: unrelated conversations often start with the same one, so editing the very first user message starts a new conversation.
_Avoid_: fork, copy

**Core memory**:
The pinned facts belonging to one managed conversation, which reach the model on every turn of that conversation.
_Avoid_: facts, notes, state

**Global memory**:
A single hand-editable block of facts about the user that reaches the model in every managed conversation.
_Avoid_: profile (that word means something else here), about-me, persona

**Compaction**:
The occasional event in a managed conversation where the oldest turns leave the model's view, are folded into the conversation's summary and core memory, and lose their thinking. When the worker can't fold them usefully, they leave the view all the same and the summary and core memory stay as they were. Apart from a change of thinking level, it is the only time the stable start of the prompt changes.
_Avoid_: eviction (one part of compaction), cleanup, truncation

**Transcript**:
The word-for-word record of every message in a conversation, kept even after those messages have left the model's view through compaction.
_Avoid_: log, history (the messages a harness sends), archive

**Full-text index**:
The keyword index over every transcript message, thinking included, kept in step as messages are recorded. Retrieval searches it.
_Avoid_: search index, FTS (except when naming SQLite's FTS5)

**Embedding**:
A vector standing for what one transcript message says (its text and tool calls, not its thinking), made by the embeddings upstream in the background after the reply. Retrieval compares the question's own embedding against it.
_Avoid_: vector (except for the sqlite-vec table that holds the second copy), encoding

**Snapshot**:
A saved copy of a conversation's summary and core memory as they stood right after one compaction. A branch starts from the latest snapshot taken at or before its branch point.
_Avoid_: checkpoint (that word means the inference engine's cache checkpoints), backup

## Retrieval

**Retrieval**:
In a managed conversation, the proxy on its own bringing parts of the transcript that compaction has taken out of the model's view back into a turn. It searches only the conversation's own transcript.
_Avoid_: recall, RAG, memory search

**Retrieved snippet**:
One piece of out-of-view transcript that retrieval brought back, carried in a turn's user message: a clip of one message, or of its thinking, labelled with the message's role and how many turns ago it was. It stays with that message, unchanged, until compaction folds the message away; while it is in view, the message it came from is not brought back again.
_Avoid_: chunk, context, hit (except for a search result before it is chosen)

**Query**:
What retrieval searches with, by its words and by its meaning (its own embedding): the new user message, followed by the model's reply before it when the message is short. The snippets it finds are stored with the query that found them.
_Avoid_: question (except in prose for users), prompt

**Ranking**:
One way retrieval orders the out-of-view messages for a query: by words, through the full-text index, or by meaning, through the embeddings. Retrieval merges its two rankings into one, so a message near the top of either can be brought back.
_Avoid_: vector search, semantic search, score

**Allowance**:
The most room, in tokens, the retrieved snippets of one turn may take. Snippets go in best first until the next won't fit.
_Avoid_: budget (that word is for thinking), limit, cap

**Relevance floor**:
How similar in meaning a hit must be to the query for retrieval to keep it. A hit below it is dropped, however well its words matched; a message not yet embedded can't be judged, so it isn't.
_Avoid_: threshold, cutoff, minimum score

**Addition**:
Something the proxy, not the harness or the model, put beside a message in the model's view: retrieved snippets, and hidden lookup calls and results. It is stored beside its message, never in the transcript, and sent unchanged on every later turn until compaction folds that message away; compaction never folds the addition itself. A branch's copy of the message carries it too. After a streamed reply's lookup rounds, the transcript holds every round's text, as the harness heard it, and the addition holds the last round's message as the model gave it, which the model's view shows in its place.
_Avoid_: injection, augmentation

**Lookup tool**:
A tool the proxy offers the model in managed conversations and answers itself, so the model can search the out-of-view transcript when it chooses to. The harness never sees the tool's calls or results.
_Avoid_: recall tool, search tool, memory tool

**Lookup round**:
One pass inside a reply in which the model called the lookup tool: its call and the proxy's result, hidden from the harness, after which the model generates again. A reply's lookup rounds are an addition, put back before the reply on later turns.
_Avoid_: hop, iteration, sub-request

**Empty answer**:
A managed reply's message in which the model thought, then ended of its own accord with no text and no tool calls.
_Avoid_: blank reply, null answer

**Answer retry**:
The one more round a managed reply gets after an empty answer: the proxy sends the model's message back as the start of its message to continue, the thinking closed and nothing after it, and the model writes its answer there. The thinking and that answer make one message, for the harness, the transcript and the model's view alike, so the retry leaves no addition. A reply gets at most one.
_Avoid_: re-ask, regeneration, nudge

**Recall**:
How much of a conversation the model can still answer about correctly, as the recall eval measures it.
_Avoid_: for retrieval or the lookup tool

## Thinking

**Thinking level**:
How much the model may reason before answering: off, or a named budget such as low, medium or high. The model is told the level as well as held to it, in the words its own chat template has for that much effort. Each profile sets a default, and a harness may override it.
_Avoid_: reasoning mode, effort (except when naming a field: the harness's `reasoning_effort` and `output_config.effort`, or the chat template's `reasoning_effort`, which `template_effort` sets)

**Reasoning budget**:
The most thinking tokens a thinking level allows in one reply, shrunk when the output cap leaves less than that beside the answer room. When it runs out, the model is given the budget message: on a streamed reply at the end of the line it is on, or a token or two past it (those the engine decodes while asked to stop), a little past the budget if need be, never into the answer room.
_Avoid_: thinking limit, max reasoning

**Budget message**:
The words written into the model's thinking, in its own voice, when the proxy ends that thinking early, because the reasoning budget ran out or the reasoning started repeating itself. The thinking closes after them and the model answers.
_Avoid_: nudge (that word is avoided for the answer retry), cutoff text, stop phrase

**Output cap**:
The most tokens a harness lets one reply have (`max_tokens`, or `max_completion_tokens` on Chat Completions), thinking included.
_Avoid_: max output, answer length

**Answer room**:
The part of a reply's output cap kept for the answer when thinking is on. The reasoning budget shrinks to fit what is left.
_Avoid_: answer budget, reserve

**Thinking governor**:
The part of the proxy that sets each request's thinking level and ends thinking early: when the reasoning starts repeating itself, and, on a streamed reply, at the first line end once the reasoning budget is spent (the thinking stops there or a token or two after).
_Avoid_: reasoning controller, think limiter
