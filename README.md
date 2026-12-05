# LocalLLMax

A local, OpenAI-compatible endpoint that lets several harnesses (chat UIs, coding agents)
hold long conversations with a local model whose working window is kept small. See
[issue #1](https://github.com/Kevinwen1999/LocalLLMax/issues/1) for the spec,
`GLOSSARY.md` for the vocabulary and `docs/adr/` for the decisions.

## Setup (Windows)

1. Python 3.12+ and the project:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python -m pip install -e ".[dev]"
   ```

2. The pinned llama.cpp build. Use CUDA 12.4 unless your driver supports CUDA 13.5
   (check with `nvidia-smi`):

   ```powershell
   mkdir tools\llama.cpp\b12835; cd tools\llama.cpp\b12835
   gh release download b12835 --repo ggml-org/llama.cpp `
     --pattern llama-b12835-bin-win-cuda-12.4-x64.zip --pattern cudart-llama-bin-win-cuda-12.4-x64.zip
   Expand-Archive llama-b12835-bin-win-cuda-12.4-x64.zip .; Expand-Archive cudart-llama-bin-win-cuda-12.4-x64.zip .
   ```

3. Models, at the paths `localllmax.toml` names (LM Studio's model folder by default):
   Qwen3.8-27B Q4_K_M (main), Qwen3.5-4B Q6_K (worker) and nomic-embed-text v1.5 Q8_0
   (embeddings), all GGUF.

4. Set `gpu` in each `[upstream.*.launch]` table to a substring of your GPU's name as
   `nvidia-smi -L` prints it.

## Run

```powershell
.\.venv\Scripts\python -m localllmax up      # all llama-servers, each pinned to its GPU, then the proxy
.\.venv\Scripts\python -m localllmax serve   # only the proxy, when the servers are already running
```

Point a harness at `http://127.0.0.1:4000/v1` (any API key) and pick a model from
`/v1/models`, e.g. `qwen3.8-passthrough`. Harnesses that speak only Anthropic's API (Claude
Code style) use `http://127.0.0.1:4000` as their base URL and get `/v1/messages`, for
passthrough profiles only. Server logs go to `logs/`.

Point a harness's small model, the one it uses for its own requests such as session titles, at
`qwen3.8-passthrough-fast` (in opencode: `"small_model": "localllmax/qwen3.8-passthrough-fast"`).
It answers with thinking off, so a title takes seconds instead of holding up your request behind
a long think, and as a passthrough profile it stores nothing. On a managed profile every title
request would be kept as a conversation of its own.

`curl http://127.0.0.1:4000/health` says when everything is ready. It answers 200 once every
llama-server has loaded its model, and 503 until then, naming each one as `ok`, `loading` or
`unreachable`. If `up` reports a port already in use, a llama-server from an earlier run (or LM
Studio's own server) still holds it. Stop it with `Stop-Process -Name llama-server`, or by
stopping LM Studio's server, and run `up` again.

The main llama-server generates one reply at a time, shared by every harness, so a request that
arrives during another reply queues behind it. The proxy log then shows `waiting for the
generation slot`, naming the waiting request's profile and the reply ahead of it
(`holder_profile=`, `holder_completion=`, and `held_seconds=`, how long it has been generating),
and later `got the generation slot after waiting` with `waited_seconds=`. A harness that seems
stuck at "working" with such a line in the log is waiting its turn, often behind a long thinking
reply or a harness's own background request (opencode's session titles, for one). A request whose
harness cancels it (or disconnects) while it waits gives up its place without reaching the engine,
logging `gave up waiting for the generation slot: the harness left`.

### Thinking levels

Each profile has a default thinking level (`off`, `low`, `medium` or `high`), and a harness can
pick another with `reasoning_effort` (Messages also takes `thinking` and `output_config.effort`).
Each level is a reasoning budget in tokens, set under `[thinking.levels]` in `localllmax.toml`.
When the budget runs out, the model is given the budget message, which closes its thinking, and
it answers.

On a streamed reply the thinking doesn't stop mid-sentence: once the budget is spent, the proxy
ends it at the first line end, through the engine's control endpoint. The cut lands at that line
end or a token or two past it: the engine goes on decoding until the call reaches it (about
34 ms, close to one decode step for Qwen3.8-27B), most likely the token already under way when the
line end reached the proxy and sometimes one more. So the budget message follows the next line's first word or two
(`…\nThen Considering the limited time…`; docs/research/line-end-cut-2026-12-04.md). The engine may think up to
`line_end_wait_tokens` (default 200) past the budget, and cuts it there if no line has ended;
that wait never comes out of the answer room. A reply that isn't streamed is cut at the budget,
as is every reply with `line_end_wait_tokens = 0`. In a managed reply with lookups, a round that
starts with the budget already spent gets no wait. The proxy logs each cut as `thinking budget
reached`, with `cut=line_end` (the cut was asked for at a line end) or `cut=engine`. A line-end
cut also logs `control_ms`, the control call's time, and `past_line_end`, the reasoning that got
past the line end before the budget message. If the engine refuses to end the thinking, the
proxy logs a warning and leaves the cut to the engine.

The model is also told its level, in its chat template's words: `[thinking.template_effort]`
names each level's `reasoning_effort` for the template. For Qwen3.8 that is `low` → `low` ("keep
your thinking brief"), `medium` → `medium` (no instruction), `high` → `xhigh` ("think carefully…
consider plausible alternatives"). Left unset, the template would tell every level `xhigh`'s
words. A table you configure replaces this one whole, and a level it leaves out is left to the
template. A `reasoning_effort` a harness puts in its own `chat_template_kwargs` is dropped: only
the level tells the template (ADR 0009). The template writes the instruction at the very start of the prompt, so changing the
level partway through a conversation reprocesses the whole prompt once; a level held for the
conversation costs nothing.

A harness's **output cap** (`max_tokens`, or `max_completion_tokens` on Chat Completions)
counts thinking as well as the answer. So when thinking is on and the harness sends a cap, the
reasoning budget shrinks to leave room for the answer:

```
answer room = max(min_answer_tokens, cap × answer_room_fraction)
budget      = min(level budget, max(min_budget_tokens, cap − answer room))
```

The defaults, under `[thinking]`, are `answer_room_fraction = 0.5`, `min_answer_tokens = 1024`
and `min_budget_tokens = 256`. With a cap of 8192, `high` thinks for at most 4096 tokens
instead of 12288, so the reply can't run out inside its thinking. The cap still reaches the
engine unchanged, and thinking is never switched off, which would cost a full reprocess. The
governor logs each shrunk budget, with the level's own budget and the cap.

A cap can still run out partway through the answer: at `medium` (4096) with a cap of 8192,
the answer gets about 4096 tokens. Every reply's usage log line shows the cap (`max_tokens=`,
`none` when the harness sent none) and the finish reason. A reply that ends on the cap is
logged as a warning naming the profile, the completion and how many of its tokens were
thinking. When you see it, raise the harness's output limit (in opencode, the model's
`limit.output`), or raise `answer_room_fraction` to give the answer more room at the cost of
thinking.

### Managed conversations

With `qwen3.8-managed` (or `qwen3.8-fast`, the same with thinking off), the proxy keeps the
conversation itself. The harness still sends its whole history; the proxy records each turn
word for word (thinking included) in `data/localllmax.db` and builds the prompt from that
record, so each turn reuses the engine's cache even when the harness drops the thinking from
its copy.

The proxy recognises the conversation from the history: the stored conversation it extends.
Editing or regenerating an earlier message starts a **branch** there, which shares the
history before that point. Chat UIs need no setup for this. A harness can instead name the
conversation with an `X-Conversation-Id` header, which then always wins; every managed
response carries the header with the conversation's id.

Admin API, on the same listener:

```powershell
curl http://127.0.0.1:4000/admin/global-memory                      # read the global memory
curl -X PUT http://127.0.0.1:4000/admin/global-memory -H "Content-Type: application/json" `
  -d '{"text": "Prefers Python. Works on Windows."}'                 # replace it
curl http://127.0.0.1:4000/admin/conversations                      # conversations, with each branch's parent
curl http://127.0.0.1:4000/admin/conversations/<id>                 # one conversation, with its summary and core memory
curl http://127.0.0.1:4000/admin/conversations/<id>/snapshots       # its summary and core memory after each compaction
curl http://127.0.0.1:4000/admin/conversations/<id>/transcript      # its transcript, and what retrieval added to it
curl -X DELETE http://127.0.0.1:4000/admin/conversations/<id>       # delete it and everything stored for it
curl "http://127.0.0.1:4000/admin/search?q=sqlite"                 # transcript messages matching a full-text query
curl -X POST http://127.0.0.1:4000/admin/background/wait            # wait until compaction and embedding have finished
```

The transcript view's `messages` are the word-for-word transcript. Beside them, `additions`
lists what the proxy added to messages in the model's view, so you can see why the model knew
(or didn't know) something; messages without additions have none. Each entry has the
message's position `seq`, its `kind` (`retrieved_snippets`, or `lookups` below), the `query` that found it, the
`text` as the model saw it after the message, and its `snippets`. Each snippet has its
`text` (the labelled passage), its `source` (`conversation_id` and `seq`: for a new branch's
first turn, the parent conversation), and its `scores` for the whole source message, even when
the snippet is its thinking: `fused` (reciprocal rank fusion), `rank_by_words` and `bm25`, and
`rank_by_meaning`, each `null` where that ranking didn't have the message, and `similarity`
(cosine, to the query), whenever both had an embedding, so it can show for a message outside
the ten best by meaning. Snippets stored before scores were recorded show an empty list.

A reply the model gave after using the lookup tool has an entry of `kind` `lookups` instead, on
the reply's own position: `rounds`, the hidden calls and results exactly as the model saw them
before the reply, `lookups`, each call's `query`, its `result` and its `snippets` (with
sources and scores, as above), and `seen`: for a streamed reply, the last round's message as the
model gave it, which the model's view holds in place of the transcript's (`null` otherwise).

```json
{"conversation_id": "c-…", "messages": [...], "additions": [
  {"seq": 9, "kind": "retrieved_snippets", "query": "Remind me which port the relay listens on?",
   "text": "<from_earlier_in_this_conversation>…</from_earlier_in_this_conversation>",
   "snippets": [{"text": "<passage role=\"assistant\" turns_ago=\"4\">…</passage>",
                 "source": {"conversation_id": "c-…", "seq": 2},
                 "scores": {"fused": 0.0328, "rank_by_words": 1, "bm25": 2.31,
                            "rank_by_meaning": 1, "similarity": 0.82}}]}]}
```

Deleting a conversation removes its transcript, snapshots, retrieved snippets, full-text index
rows and embeddings.
A conversation with branches is refused (409, naming them), since they share its history: delete
the branches first. The delete waits for compaction and embedding in progress to finish, so
none of it lands later in a new conversation given the same id. A reply generating meanwhile
still reaches its harness but isn't recorded, and the proxy logs that; the harness's next turn
starts a new conversation from its whole history.

The global memory reaches every managed conversation after its system prompt. Editing it
costs each conversation one full reprocess on its next turn.

Long conversations are **compacted**: once a conversation's prompt passes
`[managed] compaction_trigger_tokens` (24K), the worker model folds its oldest turns into the
conversation's summary, in the background after the reply, until the prompt is about
`compaction_target_tokens` (16K). The transcript keeps every message; the next turn pays one
full reprocess, and later turns reuse the cache again.

At each compaction the worker also keeps the conversation's **core memory** up to date: the
durable facts (names, decisions, constraints, preferences) from the turns it folds. It adds new
facts, updates a fact the conversation has changed and deletes one it retracted. Core memory
sits in the system prompt between the global memory and the summary.

The small worker doesn't keep to size limits it's told, so they are enforced:
- **Summary:** a summary over `summary_budget_words` (600) goes back to the worker to be condensed.
- **Core memory:** past `core_memory_max_facts` (25), it goes back to be merged down to
  `core_memory_target_facts` (20). Anything within the cap is kept.
- **Unshortened replies:** the worker sometimes hands a summary or core memory back unshortened,
  so each of these passes gets up to 3 tries.
- **Wipes:** a fold or merge that would delete more than half the facts, and at least 3, at once
  is rejected. For a merge, half is measured against the target.
- **Cut-off replies:** a worker reply cut off at `worker_max_tokens` (4,096) counts as failed.
- **Failed folds:** a failed fold is tried once more. If it fails again, the oldest turns leave the
  view anyway, with the summary and core memory as they were. The transcript still has them, and
  the prompt never grows on towards the context limit.
- **Unreachable worker:** if the worker can't be reached or refuses the request, nothing leaves the
  view, and a later turn tries again.

A branch of a compacted conversation starts from the parent's latest snapshot at or before the
branch point, so it never inherits facts or summary from turns it doesn't share, and it
compacts forward from there on its own. Its snapshots list starts with copies of the parent's
snapshots up to that one.

Once a conversation has been compacted, **retrieval** brings the turns that left the view back
when they're needed. Each new user message is searched for in the part of the transcript that
is out of view, two ways: by its words in the full-text index, and by its meaning, comparing
its embedding (made on the embeddings upstream as a `search_query: `) with the messages'
embeddings. The two rankings are merged by reciprocal rank fusion. A match whose embedding's
cosine similarity to the question's is below `[managed] retrieval_relevance_floor` (0.5 by
default) is dropped, so a question about nothing earlier adds nothing; a message not yet
embedded can still be found by its words. If the question's embedding takes longer than
`[managed] query_embedding_timeout_seconds` (0.5 by default), or the embeddings upstream is
down or not configured, the search is by words alone and the turn goes ahead. A user message
shorter than `[managed] short_query_chars` (200 by default) is searched together with the text
of the model's reply before it, so "yes, do that" still finds what was being discussed. A
message that a snippet still in view already brought back isn't brought back again.

Each match becomes a snippet: its message clipped to `[managed] snippet_clip_chars` (1,200 by
default) around the part where the query's words fall, or, when only the message's thinking
matched, a clip of that thinking. Each is labelled with its role and how many turns ago it
was, as `<passage role="assistant" turns_ago="4">`, with `kind="reasoning"` for thinking. The
snippets are added best first until the next won't fit `[managed] retrieval_allowance_tokens`
(1,000 by default, sized at four characters a token; a clip must fit in it, or the config is
refused), after the user's
text in one `<from_earlier_in_this_conversation>` block. Only the model sees the block: the
harness's messages and the transcript are unchanged. The block is stored beside its message,
and every later prompt carries it, byte for byte, so the cache still holds, even after a
restart. A branch's copies of its parent's messages carry their blocks too, so its prompt
matches the parent's up to the branch point. Compaction folds only what the harness and model
said, never a block; once a message is folded away its block goes with it, and the message
can be retrieved like any other. Deleting a conversation deletes its blocks. Nothing is added
before the first compaction, or to the tool-result steps of an agent
turn. Each retrieval logs one line with its query, the hits of each ranking (by words, by
meaning, or why there was none by meaning), how many snippets each ranking found, tokens
added and time spent. Retrieval is on for managed profiles; set
`retrieval = false` on a profile to turn it off.

From a conversation's first compaction on, the model also gets the **lookup tool**,
`lookup_earlier_conversation`, added after the harness's own tools (or alone), so it can search
the out-of-view part of the conversation itself. Its only argument is a `query` string; the result
is a block of snippets like retrieval's (same search, same messages, the same allowance per call,
nothing already in view from this turn's retrieval or earlier lookups), or a plain line saying
nothing matched. The proxy answers the tool itself, inside the reply: when
the model's message calls it, the proxy runs the search, puts the call and its result in the
model's view, and generates again. Any harness tool calls in that message are dropped, and the
model makes them again after seeing the result. The harness gets one ordinary reply, with only its
own tool calls and with usage summed over every round, and never sees the tool. One reply makes
at most `[managed] max_lookups_per_reply` lookups (3); a further call is answered "lookup limit
reached; answer from what you have"; if the model calls yet again, those calls are dropped and
the reply ends there. The **lookup rounds** are stored beside the reply and put back before it,
byte for byte, on every later request, until compaction folds the reply away; they are never
folded themselves, branches carry them, and deleting the conversation deletes them. Each round
logs one line with its queries, snippets, tokens added and time. The harness's output cap and
the reasoning budget cover the whole reply, not each round: a later round asks the engine only
for what the earlier rounds left (the budget again shrunk to leave the answer its room), and a
round that uses up the cap ends the reply on it (`finish_reason: length`). The loop detector
watches the thinking across rounds and ends it in whichever round loops, and the usage log line
and the output-cap warning describe the whole reply. Set `lookup_tool = false` on a
profile to turn it off; requests are then as with retrieval alone.

A streamed reply that may look things up reaches the harness as one stream, relayed event by
event: thinking and text from every round as they arrive (each round's set apart from the last
by a blank line), tool calls held until the model's
message ends and then sent whole (or dropped, if the message also called lookup), one completion
id, one finish at the very end, and usage summed over every round in the final usage. The
transcript records the reply as the harness heard it, every round's text; the model's view keeps
each round's own. The generation slot stays held for the whole reply, and a harness that leaves
in the middle frees it, with nothing recorded. Before the first compaction, or with
`lookup_tool = false`, a managed streamed reply is relayed the same way, except that its tool
calls go out as they arrive.

A managed reply whose model thinks and then ends without any text or tool calls (an **empty
answer**) gets one **answer retry** within the same reply: the proxy sends the model's message
back to the engine with its thinking closed and nothing after it, and the model writes the answer
there. The harness gets the thinking and that answer as one reply (one completion id, usage summed),
streamed or not, and the transcript and the model's later prompts keep it as one ordinary message,
so the retry adds nothing to the prompt. A reply that ended on the output cap isn't retried. If the
retry is empty too, or the engine refuses it, the harness gets the empty reply and the proxy logs a
warning. Every retry is logged with the reply's completion id (ADR 0008).

Every transcript message is stored ready for retrieval. Each message goes into a
**full-text index** (SQLite FTS5, thinking included) as it is recorded. In the background after the reply, the embeddings
upstream (`[managed] embedding_upstream`, `embeddings` by default) gives each message an
**embedding**. It is stored twice: as a plain BLOB beside the message, and in a
[sqlite-vec](https://github.com/asg017/sqlite-vec) table. If sqlite-vec can't be loaded, the
proxy logs that at startup and stores the BLOBs only. The table is filled from them on the
first start where it loads. If the embeddings upstream is down or not configured, turns still
succeed, and any message without an embedding is tried again after the next turn. An existing
database gains all of this on startup: its messages are indexed at once and embedded in the
background. Each conversation in the admin API shows `indexed_count`, `embedded_count` and
`vector_count` (`null` without sqlite-vec), so you can check that the pipeline is keeping up.
`/admin/search` takes an [FTS5 query](https://www.sqlite.org/fts5.html#full_text_query_syntax)
and lists up to 50 matching messages, best first, by conversation and position.

## Test

```powershell
.\.venv\Scripts\python -m ruff check src tests evals
.\.venv\Scripts\python -m mypy
.\.venv\Scripts\python -m pytest -q
```

CI runs the same three checks on every push (`.github/workflows/checks.yml`). To run them
before each commit as well, enable the repo's hook once per clone:
`git config core.hooksPath .githooks`. Reviews apply `CODING_STANDARDS.md`.

To run the tests at another commit (to show a test fails there, say), check it out into a git
worktree and run pytest inside it with this checkout's venv. pytest puts the worktree's own
`src/` first on the path, so its tests run its code and not this checkout's, which the editable
install points at. A commit from before this setting (#78's retro) needs
`$env:PYTHONPATH = "<worktree>\src;<worktree>"` for the same effect.

## Runtime eval (real hardware)

With `up` running:

```powershell
.\.venv\Scripts\python -m evals.runtime                       # conversations, verification checks, long generations
.\.venv\Scripts\python -m evals.runtime --only-long --long-runs 20   # just decode speed and the MTP garbage check
```

To compare decode speed with and without MTP, run the eval once with each `mtp` setting
in `[upstream.main.launch]`, restarting `up` in between. Each report records which setting
was configured and whether drafting was active.

Reports go to `evals/reports/`; findings are written up in `docs/research/`.

## Recall eval (real hardware)

How much of a long conversation the model still knows after compaction. It replays scripted
coding and research conversations that plant facts early, push them through several
compactions with long pastes, change one and retract another, and then ask about each one.
It also runs a LongMemEval subset through the managed profile. The main model grades every
answer with LongMemEval's judge prompts. The report gives recall per profile, per fact type
and per number of compactions, beside time to first token, cache-hit % and empty answers, and
lists every miss with the question and the answer given. Its header says when the run started
and ended and how long it took.

LongMemEval's data (277 MB, MIT licence) goes in `data/longmemeval/`:

```powershell
curl -L -o data/longmemeval/longmemeval_s_cleaned.json `
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

With `up` running (and the same `--config` as `up`):

```powershell
.\.venv\Scripts\python -m evals.recall                          # every profile, plus 6 LongMemEval questions
.\.venv\Scripts\python -m evals.recall --longmemeval 0 --profiles qwen3.8-managed   # planted facts only
.\.venv\Scripts\python -m evals.recall --skip-planted --longmemeval 30              # a bigger LongMemEval subset
# LongMemEval under managed profiles that differ only in `retrieval` and `lookup_tool`. Define
# them in the eval's config: here `qwen3.8-managed-v1` is a copy of qwen3.8-managed with
# `retrieval = false` and `lookup_tool = false`, which behaves as v1 did.
.\.venv\Scripts\python -m evals.recall --longmemeval 30 --longmemeval-profiles qwen3.8-managed-v1,qwen3.8-managed
```

Each LongMemEval question feeds about 125K tokens of chat history through compaction, which
takes several minutes (per profile it runs under). The report lists every answer with the
retrieved snippets the proxy added to its question, the lookups the model made in it, its
time to first token, and the question's prompt tokens the engine had cached and had to
process. Per profile it gives the snippets' and lookups' mean, and beside the LongMemEval
questions' median time to first token, the median of their processed prompt tokens. It also
counts each profile's empty answers, including those the answer retry then got an answer for
(found by the retry's line in the proxy log), and how many reached the harness empty, and its
budget cuts: the planted turns and answers whose thinking the reasoning budget ended, with how
many of those were cut at a line end, or a token or two past it (from the proxy log's `thinking budget reached` lines). The eval's conversations
are stored like any others, so point `up` at a config with its own `[store] path` to keep them
out of your own.

A full run takes hours, so each answer is written down as it comes. It goes in the run's results
file beside the store (for `data/eval-v2.db`, `data/eval-v2-recall-<run id>.jsonl`, the run id
being the report's). If a run is cut short, bring `up` back and resume it with the same options
it started with, plus `--resume`:

```powershell
.\.venv\Scripts\python -m evals.recall --config eval-v2.toml --longmemeval 30 --resume 20261204-090000
```

The resumed run skips every question already answered. A LongMemEval history that was only half
fed in starts again from the beginning, in a new conversation. A planted conversation cut off
between its questions is replayed, and only the questions left are asked. The judging and the
report use every answer in the file, from both parts. The report's header says when each part
ran and which answer the resume came after; the run's duration leaves out the time between parts. Planted turns' time to first token and cache hits can differ across the restart, because
the engine's cache starts cold.

The recall runs written up in `docs/research/` used `eval-baseline.toml` and `eval-v2.toml`:
`localllmax.toml` as it stood for the v1 baseline, each with its own store. Add a profile a new
run needs to the config of the runs it compares with.

## Benchmark prompts (real hardware)

A fixed prompt from `evals/prompts/`, replayed a few times through the proxy, for comparing two
settings' answers by hand. `hydropulse-launch.md` is a logistics plan (air and rail units, a
budget and its reserve, a warehouse trace, a CFO email of 120–150 words, a retail update with
banned topics) whose thinking a medium budget cuts. With `up` running:

```powershell
.\.venv\Scripts\python -m evals.benchmark                          # hydropulse-launch, passthrough, medium, 4 runs
.\.venv\Scripts\python -m evals.benchmark --effort high --runs 2
.\.venv\Scripts\python -m evals.benchmark --config eval-v2.toml --profile qwen3.8-managed --prompt evals/prompts/hydropulse-launch.md
```

`--config` must be the config `up` runs with. Through `evals.at_commit` (below), the benchmark runs only at a commit that has it and its prompts, that is from #63 on.

Each run sends the prompt alone, streamed, as a harness would. The report gives each run's time
to first token, the size of its thinking and answer, and whether the budget cut its thinking (at
a line end, or a token or two past it, or by the engine) or the loop detector ended it, then each run's whole thinking and
answer. A prompt there is fixed once committed: change it, and earlier reports stop comparing.

## An eval at a past commit

To compare with an earlier run on equal terms, run the eval with that run's code. Nothing may
be serving on the config's proxy port; this brings up its own `up`, from a temporary worktree
of the commit, and stops it after:

```powershell
.\.venv\Scripts\python -m evals.at_commit 2e425ba --config eval-v2.toml recall --longmemeval 30 --longmemeval-profiles qwen3.8-managed
```

Everything after `recall`, `runtime` or `benchmark` goes to that eval. The config is this checkout's, so
the engine, models, store and logs are this checkout's files too. So is the recall eval's results
file, which sits beside the store. A recall run cut short resumes the same way, with `--resume <run id>`
after `recall`.

- **The report:** the one the eval wrote is copied to `evals/reports/`. Reports committed at the commit are not, so a report corrected since isn't overwritten.
- **`up`'s own output:** it goes to a log of the run's own, `logs/up-<commit>-<time>.log`, which no later run overwrites. The run prints its path at the start and the end.
- **Cleanup:** a run stopped too hard for its cleanup to run (a shutdown, a killed task) leaves its worktree in `%TEMP%\localllmax-at-*`. The next run removes it first. It unlinks the LongMemEval data before removing anything, and stops, deleting nothing, if a real directory sits where the link should be.
- **One run at a time:** that cleanup would take a running one's worktree. A run refuses to start while a proxy answers on the config's port.
