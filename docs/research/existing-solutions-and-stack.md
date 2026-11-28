# Context proxy: existing solutions and stack choice

Accessed 2026-11-28. Repository facts (license, latest release, open issues, last push) come from each repo's GitHub API and release pages on that date. "Open issues" is GitHub's `open_issues_count`, which includes open PRs.

## Recommendation

**Build** a thin custom proxy. Do not adopt or extend a framework. Use **Python 3.12+ with Starlette (or FastAPI) + httpx** in a single asyncio process with a single-generation queue. Store everything in **one SQLite file using FTS5 + sqlite-vec**. Write the memory jobs yourself, at about the size of mem0's extraction prompt. Do not depend on the `mem0ai` package. Read [`mnemonic-proxy`](https://github.com/lastreload/mnemonic-proxy) closely and borrow from it. It is the closest prior art: MIT, stdlib-only Python, SQLite FTS5, aware of llama-server slots.

**Reasoning.** No surveyed project combines all four requirements: (a) pass-through of three OpenAI/Anthropic dialects that keeps coding-agent tool calls intact, (b) per-harness context ownership, (c) a thinking governor, and (d) KV/slot management for a hybrid-SSM model on llama-server. The projects that come close are either general gateways or single-purpose tools. The gateways (LiteLLM) re-parse and re-serialize every chunk, and their issue trackers show reasoning and tool-call deltas being dropped. The single-purpose tools (mnemonic-proxy, Headroom, llama-swap) each cover one slice. The agent platforms (Letta, MemOS, Cognee, Graphiti) want to own the agent loop or a graph database. They are not transparent proxies.

Current llama-server already does the hardest part of budget forcing on the server side:
- A per-request `reasoning_budget_tokens` plus `reasoning_budget_message` ([server-common.cpp](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/server-common.cpp#L1671-L1686)).
- A live `POST /v1/chat/completions/control {action: "reasoning_end"}` that ends the think block mid-stream ([README](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1595-L1609), [PR #23971](https://github.com/ggml-org/llama.cpp/pull/23971)).

The proxy therefore only needs to watch the stream and send one side-channel HTTP call. It does not need to abort and resume through `/completion`. The abort-and-resume path would also discard llama-server's tool-call parsing. With the server doing the forcing, a thin Python proxy is enough, and Python has the most relevant prior art and the most mature OpenAI type definitions.

**Main risk: prefix-cache behaviour of the hybrid SSM model.** llama.cpp says outright that hybrid/recurrent models "cannot rewind their state without a checkpoint" ([PR #26004](https://github.com/ggml-org/llama.cpp/pull/26004)). Checkpoints are spaced at least `--checkpoint-min-step` tokens apart (default 8192) ([README](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L167-L168)). Managed mode edits the middle of the prompt (rolling summary, retrieved snippets, thinking stripped from old turns). Each such edit can force a full re-prefill instead of a partial one. The slot layout must be append-only, with all volatile content at the tail. This needs measuring early, before the memory pipeline is built.

## Comparison table

Legend: ✅ yes, ⚠️ partial or with caveats, ❌ no. "Extra LLM calls" counts calls beyond the main generation for each user turn.

| Project | What it is | OpenAI-compatible proxy in front of llama-server | Streaming + tool-call passthrough | Token-level stream rewrite (budget forcing) | Per-client profiles | Windows without Docker | Extra LLM calls/turn | License | Maintenance (2026-11-28) |
|---|---|---|---|---|---|---|---|---|---|
| **llama-server** (baseline) | Inference server | n/a (it is the upstream). Serves `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | ✅ native | ✅ server-side budget + `reasoning_end` control | ⚠️ per-request params only | ✅ | 0 | MIT | b12835, 2026-11-28; 2673 open |
| **LiteLLM proxy** | Multi-provider gateway with hooks | ✅ | ⚠️ re-serializes chunks; open bugs on reasoning/tool deltas | ⚠️ `async_post_call_streaming_iterator_hook` can wrap the stream; resuming upstream is DIY | ✅ model aliases / headers | ✅ (`pip`), with Windows bugs | 0 | MIT (+ enterprise dir) | v1.111.0, 2026-11-25; 5622 open; PyPI supply-chain compromise 2026-03 |
| **Letta** (now Letta Code) | Stateful agent harness | ⚠️ `/v1/chat/completions` where model = agent; uses only last user message | ❌ client tools not forwarded | ❌ | ⚠️ per agent | ✅ (npm/uv) | ≥1 (agent loop, memory tools, sleeptime) | Apache-2.0 | letta-code v0.34.72, 2026-11-27; old server retired (0.16.8, 2026-05-14) |
| **mem0** (library) | Memory extraction + hybrid retrieval | ⚠️ in-process `Mem0().chat.completions` wrapper via litellm, not an HTTP proxy | ⚠️ passes `stream`/`tools` to litellm | ❌ | ❌ | ✅ | 1 per `add()` (ADD-only since v2) + embeddings | Apache-2.0 | v2.2.1, 2026-09-25; 1026 open |
| **OpenMemory** | (was) mem0 MCP memory server | ❌ | n/a | ❌ | ❌ | n/a | n/a | MIT | Removed from mem0 monorepo 2026-07-29; name now used for an unrelated session-porting CLI |
| **Graphiti** | Temporal knowledge-graph library | ❌ | n/a | ❌ | ❌ | ⚠️ needs Neo4j/FalkorDB or embedded "Relate" | Several per episode (extract/dedupe nodes and edges, summarize) | Apache-2.0 | graphiti-core 0.32.1, 2026-11-24; 586 open |
| **Zep** | Cloud product; repo is examples only | ❌ | n/a | ❌ | ❌ | ❌ (cloud) | n/a | Apache-2.0 (examples) | Active, but no OSS server |
| **Open WebUI Filter Functions** | In-app inlet/stream/outlet hooks | ❌ only for traffic through Open WebUI | ✅ for OWUI traffic | ⚠️ per-chunk edit; no abort/resume | ✅ per model | ✅ (pip) | 0 | Open WebUI License (BSD-3 + branding) | v0.13.5, 2026-11-25 |
| **Open WebUI Pipelines** | Separate OpenAI-API plugin server | ⚠️ (was) | ⚠️ | ⚠️ | ✅ | ✅ | 0 | MIT | **Archived, "Do not use"** |
| **llama-swap** | Go model-swapping proxy | ✅ transparent | ✅ | ❌ (request param filters only) | ⚠️ model IDs, runtime profiles | ✅ native `.exe` | 0 | MIT | v277, 2026-11-27; 116 open |
| **LocalAI** | All-in-one inference platform | ❌ replaces llama-server instead of fronting it | ✅ | ❌ | ⚠️ | ⚠️ Windows "experimental" | 0 | MIT | v5.0.1, 2026-11-20 |
| **TabbyAPI** | ExLlamaV3 server | ❌ exllama only, no GGUF | ✅ | ❌ | ❌ | ✅ | 0 | AGPL-3.0 | No GitHub releases; pushed 2026-11-26 |
| **Memobase** | User-profile memory server | ❌ | n/a | ❌ | ❌ | ❌ (Postgres + Redis, Docker) | Fixed 3 per buffer flush | Apache-2.0 | Last commit 2026-01-11 (stale) |
| **MemOS** | Memory OS + harness plugins | ❌ | n/a | ❌ | ❌ | ⚠️ server needs Neo4j + Qdrant; local plugin targets specific harnesses | ≥1 | Apache-2.0 | v2.0.36, 2026-11-09 |
| **Cognee** | Knowledge-graph ETL ("cognify") | ❌ | n/a | ❌ | ❌ | ✅ (SQLite + LanceDB + Ladybug defaults) | Several per ingest | Apache-2.0 | v1.6.11, 2026-11-26; 1129 open |
| **LangGraph** (+ SqliteStore) | Agent framework / store | ❌ | n/a | ❌ | n/a | ✅ | Depends on graph | MIT | cli 0.4.44, 2026-11-25 |
| **LangMem** | Memory-extraction library on LangGraph | ❌ | n/a | ❌ | ❌ | ✅ | ≥1 per manager run | MIT | PyPI 0.0.30, 2025-10-27; deps-only commits since |
| **mnemonic-proxy** | Context proxy for coding agents on local servers | ✅ (OpenAI + Anthropic) | ✅ | ❌ | ⚠️ model profiles | ✅ | 0 normally (handoff notes when a segment fills) | MIT | 0.3.35, 2026-11-22; created 2026-10; 4 contributors |
| **Headroom** | Context-compression proxy/library | ✅ | ✅ | ❌ | ⚠️ per wrapped agent | ✅ | 0 (local compressor, not an LLM) | Apache-2.0 | v0.45.0, 2026-11-22; 345 open |
| **KeepRoLLMing** | Routing/admission gateway for local LLMs | ✅ | ✅ | ❌ | ✅ routes | ✅ | 0 | AGPL-3.0 | Alpha, 14 stars |
| **kiwi-mem** | Memory gateway for "AI companions" | ✅ | ⚠️ | ❌ | ⚠️ | ❌ (Docker + Postgres/pgvector) | ≥1 | AGPL-3.0 (per README) | Pushed 2026-10-09 |

## Q1. Existing projects

### llama-server itself (the baseline every option builds on)

Recent llama-server covers several of the requirements natively, so it is evaluated first.

- **Dialects.** It serves OpenAI Chat Completions, OpenAI Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`, with tools under `--jinja`) ([README endpoint list](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1706), [L1845-L1894](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1845-L1894)). Claude-Code-style tools speak Anthropic Messages, so the proxy can pass `/v1/messages` through instead of translating it.
- **Budget forcing.**
  - Server-wide flags: `--reasoning-budget N` and `--reasoning-budget-message` ([README L244-L245](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L244-L245)).
  - Per request: the chat handler reads `reasoning_budget_tokens` (alias `thinking_budget_tokens`), `reasoning_budget_message` and `reasoning_control` from the body ([server-common.cpp L1671-L1686](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/server-common.cpp#L1671-L1686)).
  - Mechanism: a sampler that, once the budget runs out, masks logits so that the forced sequence (message plus end-of-thinking tag) is emitted ([reasoning-budget.cpp](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/common/reasoning-budget.cpp#L296-L315)).
  - Qwen-specific fixes landed in [PR #28869](https://github.com/ggml-org/llama.cpp/pull/28869) (force `\n</think>` for qwen3-coder) and [PR #31374](https://github.com/ggml-org/llama.cpp/pull/31374).
- **Live think cut-off.** With `reasoning_control: true`, a client can `POST /v1/chat/completions/control` with `{id, action: "reasoning_end"}` while the SSE stream is still running ([README L1595-L1609](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1595-L1609)). This moves the same sampler into its FORCING state ([reasoning-budget.cpp L296-L315](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/common/reasoning-budget.cpp#L296-L315); merged in [PR #23971](https://github.com/ggml-org/llama.cpp/pull/23971), 2026-06-02).
- **Exact token counting.** `/tokenize`, `/apply-template` (renders the real chat template) and `/v1/chat/completions/input_tokens` ([README L696](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L696), [L747-L757](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L747-L757), [L1828-L1841](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1828-L1841)).
- **KV/slot state.**
  - Slot files: `/slots/{id}?action=save|restore|erase` with `--slot-save-path` ([README L1272-L1321](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1272-L1321)). Save files have carried context checkpoints since [PR #26004](https://github.com/ggml-org/llama.cpp/pull/26004) (2026-10-08). Before that PR, restoring a slot for a hybrid model such as Qwen3.5 forced a full re-prefill.
  - Automatic host-RAM prompt cache: `--cache-ram` (default 8192 MiB) and `--cache-idle-slots` ([README L169-L171](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L169-L171), [PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391)). It keeps several conversations' prompt state in RAM and swaps in the best prefix match. On a 96 GB machine this may make manual save/restore unnecessary, but that needs testing on the hybrid model.
  - Checkpoint tuning: `--ctx-checkpoints` (default 32 per slot) and `--checkpoint-min-step` (default 8192) ([README L167-L168](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L167-L168)). A checkpoint is created when prompt processing finishes ([PR #15293](https://github.com/ggml-org/llama.cpp/pull/15293)).
- Maintenance: builds ship several times a day (b12835 on [2026-11-28](https://github.com/ggml-org/llama.cpp/releases)), and the project moved to semver ([v1.1.0, PR #33043](https://github.com/ggml-org/llama.cpp/pull/33043)). MIT.

### LiteLLM proxy

- **What it does.** A multi-provider gateway with a hook system on `CustomLogger`: `async_pre_call_hook`, which can rewrite the request ([source L464](https://github.com/BerriAI/litellm/blob/ccb97776b12b23392c77c0837d471b6dbcb3f5bd/litellm/integrations/custom_logger.py#L464)); `async_post_call_streaming_hook`; and `async_post_call_streaming_iterator_hook`, which receives the whole upstream stream and yields its own chunks ([source L582-L589](https://github.com/BerriAI/litellm/blob/ccb97776b12b23392c77c0837d471b6dbcb3f5bd/litellm/integrations/custom_logger.py#L582-L589); [docs](https://docs.litellm.ai/docs/proxy/call_hooks)).
- **As a proxy in front of llama-server.** Yes, as an OpenAI-compatible upstream. Profiles can be model aliases, one per harness.
- **Streaming and tool fidelity.**
  - LiteLLM parses upstream chunks into its own `ModelResponseStream` types and re-emits them. That is the opposite of byte-faithful passthrough.
  - Open or recent issues match the failure modes we care about: reasoning content dropped from streams ([#41049](https://github.com/BerriAI/litellm/issues/41049), [#27492](https://github.com/BerriAI/litellm/issues/27492)), and the `/v1/messages` adapter dropping `input_json_delta` for tool_use and dropping thinking blocks when the backend is an OpenAI-compatible chat API ([#29491](https://github.com/BerriAI/litellm/issues/29491), [#29518](https://github.com/BerriAI/litellm/issues/29518); both closed 2026-06).
- **Token-level rewriting.** Possible in the iterator hook, since it is arbitrary async Python that can yield anything. The docs describe no abort or upstream-resume mechanism ([docs](https://docs.litellm.ai/docs/proxy/call_hooks)), so budget forcing has to be hand-written inside the hook. That is the same work as in a custom proxy, plus LiteLLM's abstractions.
- **Windows.** Installs with pip. Open Windows bugs include the proxy exiting at startup when stdout is not UTF-8 ([#42366](https://github.com/BerriAI/litellm/issues/42366)) and CRLF tiktoken files in the win_amd64 wheel ([#50748](https://github.com/BerriAI/litellm/issues/50748)).
- **Extra LLM calls:** 0.
- **License:** MIT outside `enterprise/` ([LICENSE](https://github.com/BerriAI/litellm/blob/main/LICENSE)).
- **Maintenance.** Very active ([v1.111.0, 2026-11-25](https://github.com/BerriAI/litellm/releases/tag/v1.111.0); 5622 open issues and PRs). **Supply-chain caution:** PyPI releases 1.82.7 and 1.82.8 carried a credential stealer in March 2026 ([LiteLLM security update](https://docs.litellm.ai/blog/security-update-march-2026), [PYSEC-2026-2](https://osv.dev/vulnerability/PYSEC-2026-2)).

### Letta (formerly MemGPT)

- **Status change.** The `letta-ai/letta` README now says the V1 API server is retired: it moved to the `archive` branch, and current source lives in `letta-ai/letta-code` ([README](https://github.com/letta-ai/letta)). The last server release is [0.16.8 (2026-05-14)](https://github.com/letta-ai/letta/releases/tag/0.16.8).
- **What Letta Code is.** A TypeScript agent harness with memory blocks, MemFS, sleeptime "dreaming" and an App Server. Letta Cloud is the default backend ([README](https://github.com/letta-ai/letta-code)). Automatic dreaming is off by default on native Windows (same README).
- **OpenAI-compatible endpoint.**
  - The App Server exposes `/v1/models`, `/v1/chat/completions` and `/v1/responses`, where `model` resolves to a Letta agent ([app-server-openai.ts](https://github.com/letta-ai/letta-code/blob/120685984d8f132acc1fd93656a6b715a9e44a85/src/websocket/app-server-openai.ts#L44-L60)).
  - The request type has only `model`, `messages` and `stream` ([L49-L53](https://github.com/letta-ai/letta-code/blob/120685984d8f132acc1fd93656a6b715a9e44a85/src/websocket/app-server-openai.ts#L49-L53)), and the handler takes only the **last user message** ([L117-L120](https://github.com/letta-ai/letta-code/blob/120685984d8f132acc1fd93656a6b715a9e44a85/src/websocket/app-server-openai.ts#L117-L120)).
  - So it is "agent-as-a-model". Client-supplied `tools` (Cline, Aider, Continue) are not forwarded, which disqualifies it for coding agents.
- **Extra LLM calls.** At least one: an agent step loop plus memory-edit tool calls.
- **License:** Apache-2.0.
- **Maintenance.** letta-code is very active ([v0.34.72, 2026-11-27](https://github.com/letta-ai/letta-code/releases/tag/v0.34.72); 412 open).

### mem0 and OpenMemory

- **What mem0 does now.** v2.0.0 (2026-04-16) redesigned extraction as **"single-pass, ADD-only … One LLM call per `add()`. No separate UPDATE/DELETE pass"**. It added hybrid retrieval (semantic + BM25 + entity boost) and replaced graph memory with entity linking ([release notes](https://github.com/mem0ai/mem0/releases/tag/v2.0.0); code: ["Phase 2: LLM extraction (single call)"](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/memory/main.py#L942)). The "mem0-style add/update/delete" in our design describes **v1** behaviour, which mem0 itself abandoned.
- **Proxy mode.** `mem0.proxy.main.Mem0().chat.completions.create` is an in-process wrapper, not an HTTP server. It stores the turn, searches memories, rewrites the **last user message** to include them, then calls `litellm.completion(..., stream=..., tools=...)` ([source L100-L124](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/proxy/main.py#L100-L124)). It also raises an error unless litellm reports that the model supports function calling ([L95-L98](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/proxy/main.py#L95-L98)).
- **Storage fit.**
  - The default vector store is Qdrant ([configs.py L7-L9](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/vector_stores/configs.py#L7-L9)).
  - There is no sqlite-vec backend ([vector_stores/](https://github.com/mem0ai/mem0/tree/cae3d8cda89437863e047a311688d7f44cceef60/mem0/vector_stores)), so using mem0 means running a second store next to our SQLite.
  - Telemetry to PostHog is **on by default** (`MEM0_TELEMETRY` defaults to `"True"`; [telemetry.py L14-L16](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/memory/telemetry.py#L14-L16)).
- **License and maintenance.** Apache-2.0. Active ([v2.2.1, 2026-09-25](https://github.com/mem0ai/mem0/releases/tag/v2.2.1); 1026 open).
- **OpenMemory** (mem0's MCP memory server) was **removed from the monorepo on 2026-07-29** ([commit ea2ee075](https://github.com/mem0ai/mem0/commit/ea2ee075)). The `mem0ai/openmemory` repo is now an unrelated tool that ports sessions between coding harnesses ([repo](https://github.com/mem0ai/openmemory)). Don't plan around it.

### Zep / Graphiti

- **Zep.** The `getzep/zep` repo is now "**not** Zep's product or service". It holds only examples for Zep Cloud ([README](https://github.com/getzep/zep)). There is no self-hostable server to use as a proxy.
- **Graphiti.** A temporal knowledge-graph library: entities, and facts with validity windows ([README](https://github.com/getzep/graphiti)).
  - Backends: Neo4j, FalkorDB, Neptune, or the embedded "Relate" (Python ≥3.11, no server) (same README).
  - It "works best with LLM services that support Structured Output". Local llama.cpp is reachable through its OpenAI-compatible endpoint (same README).
  - Each episode runs several LLM prompts: node extraction, node dedupe, edge extraction, edge dedupe, summaries ([prompts/](https://github.com/getzep/graphiti/tree/main/graphiti_core/prompts)). That is too heavy for a single 3070 worker that runs after every turn.
  - Not a proxy. Apache-2.0. Active ([graphiti-core 0.32.1 on PyPI, 2026-11-24](https://pypi.org/project/graphiti-core/); 586 open).

### Open WebUI Pipelines and Filters

- **Pipelines is archived**: "Do not use Pipelines, not for new setups and not for existing ones … no security fixes" ([README](https://github.com/open-webui/pipelines)).
- **Filter Functions** run inside Open WebUI ([docs](https://docs.openwebui.com/features/extensibility/plugin/functions/filter)):
  - `inlet` runs once per turn, `request` before each model call, `stream` per chunk (it can rewrite `delta`), and `outlet` on the finished response.
  - No abort or restart mechanism is documented for `stream`.
  - They also run for direct API callers of Open WebUI, but only for traffic that goes **through Open WebUI**. Cline, Aider and Claude-Code-style tools do not.
- Useful for OWUI-only extras. Not the core.
- **License:** the custom "Open WebUI License" ([LICENSE](https://github.com/open-webui/open-webui/blob/main/LICENSE)).
- **Maintenance:** [v0.13.5 (2026-11-25)](https://github.com/open-webui/open-webui/releases/tag/v0.13.5).

### llama-swap

- **What it does.** A single-binary Go proxy that hot-swaps upstream servers. It serves OpenAI and Anthropic endpoints, the llama-server extras (`/completion`, `/infill`, `/props`), runtime "profiles", TTL unload and a request inspector ([README](https://github.com/mostlygeek/llama-swap)).
- **Request rewriting.** Request filters (`stripParams`/`setParams`; [filters.go](https://github.com/mostlygeek/llama-swap/blob/main/internal/server/filters.go)). No stream rewriting.
- **Windows.** A native Windows zip in every release ([v277](https://github.com/mostlygeek/llama-swap/releases/tag/v277)).
- **License and maintenance.** MIT, very active (v277 on 2026-11-27; 116 open).
- **Role.** Optional. Put it *behind* our proxy only if model swapping is wanted. llama-server also has a built-in router mode now ([README L2075-L2079](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L2075-L2079)).

### LocalAI

- **What it does.** A full platform with its own backends (llama.cpp, vLLM, and others), chats, agents, MCP and add-ons ([README](https://github.com/mudler/LocalAI)). It *replaces* llama-server rather than fronting it.
- **Windows.** The Windows desktop installer is "experimental", and the documented server paths are the Linux install script and Docker (same README). A `windows-amd64.exe` is published in [v5.0.1](https://github.com/mudler/LocalAI/releases/tag/v5.0.1).
- **License:** MIT.
- **Fit:** not suitable.

### TabbyAPI

- **What it does.** A FastAPI server for the ExLlamaV3/V2 backends only ([README](https://github.com/theroyallab/tabbyAPI)). It has OpenAI-style tool calling but cannot serve our GGUF or front llama-server.
- **License:** AGPL-3.0. There are no GitHub releases, though the repo was pushed 2026-11-26.
- **Fit:** not suitable.

### Memobase, MemOS, Cognee, LangGraph and LangMem

- **Memobase.** User-profile memory with batching buffers. It went from "3-10" to "a fixed 3" LLM calls per flush in 0.0.40, and its stack is FastAPI + Postgres + Redis, "Fully dockerized" ([README](https://github.com/memodb-io/memobase)). The last commit was 2026-01-11. Stale and server-heavy.
- **MemOS.**
  - Self-host needs Neo4j + Qdrant. The "Local Plugin" uses SQLite with FTS5 + vector, but targets the OpenClaw, Hermes and DeepSeek harnesses specifically ([README](https://github.com/MemTensor/MemOS)).
  - [v2.0.36 (2026-11-09)](https://github.com/MemTensor/MemOS/releases/tag/v2.0.36). Apache-2.0.
  - Not a proxy. The hybrid FTS5 + vector design of its local plugin does confirm our storage choice.
- **Cognee.**
  - Graph ETL. Embedded defaults are LanceDB for vectors ([config.py L32](https://github.com/topoteretes/cognee/blob/main/cognee/infrastructure/databases/vector/config.py#L32)) and "ladybug" for the graph ([graph config L47](https://github.com/topoteretes/cognee/blob/main/cognee/infrastructure/databases/graph/config.py#L47)).
  - The API server defaults to multi-tenant auth unless `ENABLE_BACKEND_ACCESS_CONTROL=false` ([README](https://github.com/topoteretes/cognee)).
  - Ingest makes several LLM calls. Active ([v1.6.11, 2026-11-26](https://github.com/topoteretes/cognee/releases/tag/v1.6.11); 1129 open). Apache-2.0. Not a proxy.
- **LangGraph and LangMem.**
  - LangGraph is an agent framework. Its `SqliteStore` uses sqlite-vec for vector search ([store/sqlite/base.py](https://github.com/langchain-ai/langgraph/blob/main/libs/checkpoint-sqlite/langgraph/store/sqlite/base.py)).
  - LangMem adds hot-path memory tools and a "background memory manager" that extracts and consolidates memories ([README](https://github.com/langchain-ai/langmem)). Its last PyPI release was [0.0.30 on 2025-10-27](https://pypi.org/project/langmem/), with only dependency bumps since ([commits](https://github.com/langchain-ai/langmem/commits/main)).
  - Both are MIT. Neither is a proxy, and both would pull in the LangChain stack for what is roughly two prompts.

### Memory and context proxies found by searching GitHub

- **mnemonic-proxy.** This is the closest match ([README](https://github.com/lastreload/mnemonic-proxy)).
  - It sits between a coding agent and llama-server, Ollama or LM Studio, speaking both OpenAI and Anthropic.
  - It masks old tool outputs **and old reasoning** with one-line receipts, archives the originals verbatim in SQLite (FTS5), and injects a `recall` tool that it answers itself.
  - It starts "segments" with handoff notes when the window fills, and saves and restores llama-server slot state (`--slot-save-path`, autosave before a switch, pinned slot with `--parallel N`) ([engines.md](https://github.com/lastreload/mnemonic-proxy/blob/main/docs/engines.md)).
  - It has no runtime dependencies (`dependencies = []`, "standard library only (sqlite3 with FTS5)"), and installs `tokenizers` + `jinja2` optionally for exact counts ([pyproject.toml](https://github.com/lastreload/mnemonic-proxy/blob/main/pyproject.toml)).
  - What it lacks for us: semantic/vector retrieval ("Search is by words, not by meaning"), summaries or core memory, and a thinking governor.
  - MIT. Young: created 2026-10-05, 4 contributors, [0.3.35 on PyPI (2026-11-22)](https://pypi.org/project/mnemonic-proxy/). **Borrow its slot handling and its tool-output masking. Fork only if its maintenance holds up.**
- **Headroom.** A context-compression library and proxy ([README](https://github.com/headroomlabs-ai/headroom)).
  - It compresses tool outputs, logs and RAG chunks with local compressors, and keeps originals retrievable through "CCR".
  - Its "CacheAligner … never rewrites prompts" and its "live-zone compression" ("The frozen prefix stays byte-identical") are exactly the cache discipline we need.
  - Apache-2.0, [v0.45.0 (2026-11-22)](https://github.com/headroomlabs-ai/headroom/releases/tag/v0.45.0). A candidate *library* for compressing tool outputs in managed mode.
- **KeepRoLLMing.** AGPL-3.0, alpha, 14 stars ([README](https://github.com/danielebruneo/KeepRoLLMing)). Routing and admission control with "cache affinity". Too early to depend on.
- **kiwi-mem.** A memory gateway for companion chat on FastAPI + Postgres/pgvector + Docker, AGPL per its README ([README](https://github.com/LucieEveille/kiwi-mem)). Docker-first, with a non-coding focus.

## Q2. Build vs. adopt vs. extend

| Option | Makes easy | Blocks or makes hard |
|---|---|---|
| **A. Thin custom proxy (recommended)** | Byte-level SSE passthrough for passthrough-mode harnesses. Exact control of prompt ordering for cache hits. Per-request `reasoning_budget_tokens` plus a side-channel `reasoning_end` control call. One queue and slot manager that knows about checkpoints. | We own the edge cases of three dialects (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`). Mitigated by passing them through to llama-server's native handlers instead of translating. |
| **B. Extend LiteLLM with hooks** | Request rewriting in `async_pre_call_hook`. Model-alias profiles. Logging and UI. | Every chunk is re-serialized through LiteLLM types, with a record of reasoning/tool-delta loss ([#29491](https://github.com/BerriAI/litellm/issues/29491), [#29518](https://github.com/BerriAI/litellm/issues/29518), [#41049](https://github.com/BerriAI/litellm/issues/41049)). The side-channel control call needs the upstream completion `id` from inside the iterator hook, which is possible but not a documented use. Large dependency surface with a recent supply-chain incident ([blog](https://docs.litellm.ai/blog/security-update-march-2026)). It gives none of the memory or slot logic, which is the bulk of the work. |
| **C. Custom proxy + mem0 as a library** | Extraction prompt, hybrid scoring and entity boost come for free. | ADD-only since v2 ([release](https://github.com/mem0ai/mem0/releases/tag/v2.0.0)), which conflicts with our update/delete core-memory design. Needs a second vector store (no sqlite-vec; [vector_stores/](https://github.com/mem0ai/mem0/tree/cae3d8cda89437863e047a311688d7f44cceef60/mem0/vector_stores)). Telemetry on by default. Pulls in litellm transitively for the proxy module ([proxy/main.py L10](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/proxy/main.py#L10)). Better to copy the *approach* (one structured-output call, integer IDs to stop the model inventing them, hash dedup; [main.py L920-L960](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/memory/main.py#L920-L960)) into about 200 lines that use llama-server `json_schema` on the 3070 model ([README L1467](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1467)). |
| **D. Use Letta** | Mature memory-block model and sleeptime consolidation. | Its OpenAI endpoint takes only the last user message and no client tools ([source](https://github.com/letta-ai/letta-code/blob/120685984d8f132acc1fd93656a6b715a9e44a85/src/websocket/app-server-openai.ts#L49-L120)), which breaks every coding agent. It owns the loop, so the thinking governor is impossible. The OSS server was retired ([README](https://github.com/letta-ai/letta)). |
| **E. Fork mnemonic-proxy** | Already handles llama-server slot save/restore, masking of old reasoning, an SQLite archive, and both OpenAI and Anthropic ([README](https://github.com/lastreload/mnemonic-proxy)). | Different philosophy (verbatim recall, no summaries or vectors). Young codebase with 4 contributors. Would still need the governor, vectors, core memory and profiles. A good fallback if A stalls. |

**How each option handles the three hard requirements.**

- **Budget forcing.** Native in llama-server, so with option A it costs one extra HTTP call. Recommended mechanics:
  - Send `reasoning_budget_tokens`, `reasoning_budget_message` and `reasoning_control: true` for each profile.
  - Count the `reasoning_content` deltas in the stream.
  - On a repetition-loop detection, `POST /v1/chat/completions/control {id, action:"reasoning_end"}` ([README L1595-L1609](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1595-L1609)).
  - Keep the abort, append `</think>` and resume via `/completion` path only as a fallback. Raw `/completion` returns raw text, so the proxy would then have to parse Qwen tool calls itself.
  - Caveat: the forced message is fixed per request (`reasoning_budget_message`), so "loop" and "budget" nudges cannot differ within one request. This is inferred from [server-common.cpp L1684](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/server-common.cpp#L1684) and [reasoning-budget.cpp](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/common/reasoning-budget.cpp#L296-L315); verify it.
- **Tool-call fidelity.** For passthrough profiles, forward upstream SSE bytes unchanged and only *observe* them. For managed profiles, rewrite only the request's `messages`, keep `tools`/`tool_choice` untouched, and keep the `tool_call_id` pairing intact when old turns are evicted. Evict assistant `tool_calls` together with their `tool` results, as mnemonic-proxy's receipts do.
- **Prefix-cache-friendly ordering.**
  - Order the slots as: [system, pinned core memory (changes rarely)] → [rolling summary (append-only, rewritten only at coarse epochs)] → [recent turns, oldest first] → [retrieved snippets + current message at the tail].
  - Anything that changes every turn must sit after the last stable checkpoint. Hybrid models cannot rewind otherwise ([PR #26004](https://github.com/ggml-org/llama.cpp/pull/26004)). Headroom's "frozen prefix stays byte-identical" rule is the right model ([README](https://github.com/headroomlabs-ai/headroom)).

## Q3. Language and framework

| Criterion | Python (Starlette/FastAPI + httpx) | TypeScript (Node/Bun + Hono/Fastify) | Go |
|---|---|---|---|
| SSE proxy ergonomics | `httpx` streaming `aiter_raw`/`aiter_lines` plus Starlette `StreamingResponse`, or [sse-starlette 3.7.1](https://github.com/sysid/sse-starlette/releases) | [Hono `streamSSE`](https://hono.dev/docs/helpers/streaming), with disconnect detected via `stream.aborted`; web-standard `fetch` body streams | `net/http` + `http.Flusher` is simple and robust. llama-swap is a production Go SSE proxy ([repo](https://github.com/mostlygeek/llama-swap)) |
| Exact tokenizer | Any language can call llama-server `/tokenize`, `/apply-template` and `/v1/chat/completions/input_tokens` ([README](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1828-L1841)). Offline: `tokenizers` ([PyPI 0.23.3](https://pypi.org/project/tokenizers/)), which mnemonic-proxy uses ([pyproject](https://github.com/lastreload/mnemonic-proxy/blob/main/pyproject.toml)) | Same HTTP route; JS tokenizers are less exact for new vocabularies | Same HTTP route |
| Memory/embedding pipeline libs | Richest: mem0, LangMem, Graphiti and Headroom are all Python-first (repos above) | mem0-ts exists ([ts-v3.3.1](https://github.com/mem0ai/mem0/releases/tag/ts-v3.3.1)); Letta Code is TS | Thin ([langchaingo v0.1.15](https://github.com/tmc/langchaingo/releases)) |
| sqlite-vec bindings | `pip install sqlite-vec`, with a win_amd64 wheel ([PyPI files](https://pypi.org/project/sqlite-vec/#files)) | `npm install sqlite-vec` ([README](https://github.com/asg017/sqlite-vec)); [better-sqlite3 v13.2.0](https://github.com/WiseLibs/better-sqlite3/releases) | CGO via mattn, or the WASM `ncruces` driver without CGO ([sqlite-vec Go docs](https://alexgarcia.xyz/sqlite-vec/go.html)). CGO on Windows needs a MinGW toolchain |
| Windows friendliness | Good. uvicorn skips uvloop on win32 and uses the stdlib asyncio loop ([uvicorn pyproject](https://github.com/encode/uvicorn/blob/master/pyproject.toml)). Avoid LiteLLM's Windows quirks by not depending on it | Good on Node; Bun ships Windows builds ([bun-v1.4.5](https://github.com/oven-sh/bun/releases)) | Best: one static `.exe` |
| OpenAI type definitions | Official `openai` SDK, pydantic models for `ChatCompletionChunk` and others ([v3.60.0, 2026-11-26](https://github.com/openai/openai-python/releases)); `anthropic` SDK for Messages | Official `openai` ([v7.65.0](https://github.com/openai/openai-node/releases)), arguably the best-typed | Official `openai-go` ([v3.108.0](https://github.com/openai/openai-go/releases)) |

**Pick Python.** Most of the work is I/O-bound glue: one stream at a time, background jobs on a second llama-server. Python has the closest prior art to read or fork (mnemonic-proxy, Headroom, the mem0 prompts) and mature types. Use the official SDK *types* only for validating and constructing the proxy's own messages. Do not use the SDK client on the passthrough path: forward raw bytes so that unknown fields such as `reasoning_content`, `timings` and `prompt_progress` are preserved. TypeScript is a close second if the author prefers it. Choose Go only if a single binary matters more than the memory ecosystem.

## Q4. Storage

| Option | Embedded, no server | Windows | Hybrid keyword + vector | Bindings maturity | Scale fit (≈10⁴–10⁵ rows) | Notes |
|---|---|---|---|---|---|---|
| **SQLite + FTS5 + sqlite-vec** (recommended) | ✅ | ✅ win_amd64 wheel ([PyPI](https://pypi.org/project/sqlite-vec/#files)) | ✅ FTS5 and vec0 fused with RRF in one SQL query ([author's hybrid guide](https://alexgarcia.xyz/blog/2024/sqlite-vec-hybrid-search/index.html)) | Python, Node, Go, Rust, Ruby ([README](https://github.com/asg017/sqlite-vec)); also used by LangGraph's SqliteStore ([source](https://github.com/langchain-ai/langgraph/blob/main/libs/checkpoint-sqlite/langgraph/store/sqlite/base.py)) | ✅ exact KNN is fine at this size | Turns, summaries, facts, FTS and vectors in one file with one transaction. **Risk:** "pre-v1, expect breaking changes" ([README](https://github.com/asg017/sqlite-vec)); last stable [v0.1.9, 2026-03-31](https://github.com/asg017/sqlite-vec/releases/tag/v0.1.9); alpha IVF work as of 2026-05 ([commits](https://github.com/asg017/sqlite-vec/commits/main)); 252 open; effectively one maintainer. Mitigation: keep the embeddings also as BLOBs in a plain table so the index can be rebuilt or swapped. |
| **LanceDB** | ✅ | ✅ win_amd64 wheel ([PyPI](https://pypi.org/project/lancedb/#files)) | ✅ built in; "Reciprocal Rank Fusion (RRF) is the default"; needs an explicit FTS index ([docs](https://docs.lancedb.com/search/hybrid-search)) | Python, TypeScript, Rust | ✅ | Active ([v0.41.0, 2026-10-29](https://github.com/lancedb/lancedb/releases/tag/v0.41.0)). Good runner-up, but it adds a second store next to SQLite for the relational data. |
| **Chroma** | ✅ `PersistentClient` | ✅ wheel ([PyPI](https://pypi.org/project/chromadb/#files)) | ❌ locally. "Search API is available in Chroma Cloud only" ([docs](https://docs.trychroma.com/cloud/search-api/overview)) | Python, JS | ✅ | Last release [1.5.9 (2026-05-05)](https://github.com/chroma-core/chroma/releases/tag/1.5.9); 1002 open. |
| **Qdrant** local mode | ✅ `QdrantClient(path=...)`, pure Python | ✅ (server also has a native Windows zip, [v1.20.2](https://github.com/qdrant/qdrant/releases/tag/v1.20.2)) | ✅ sparse vectors + RRF fusion are implemented in local mode ([local/sparse.py](https://github.com/qdrant/qdrant-client/tree/master/qdrant_client/local), [local_collection.py](https://github.com/qdrant/qdrant-client/blob/master/qdrant_client/local/local_collection.py)) | Excellent clients | ⚠️ "Local mode is useful for development, prototyping and testing" ([README](https://github.com/qdrant/qdrant-client)) | mem0's default ([configs.py](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/vector_stores/configs.py#L7-L9)). Upgrade path is the Windows server binary. |
| **DuckDB + vss** | ✅ | ✅ ([PyPI duckdb 2.0.1](https://pypi.org/project/duckdb/#files)) | ⚠️ FTS index needs `incremental = 1` or rebuilds ([FTS docs](https://duckdb.org/docs/2.0/core_extensions/full_text_search.html)) | Good | ⚠️ | HNSW persistence is experimental, WAL recovery for the index "not yet properly implemented", "do not use this feature in production" ([vss docs](https://duckdb.org/docs/2.0/core_extensions/vss.html)). Column-store OLAP is a poor fit for many small appends. |
| **Postgres + pgvector** | ❌ server | ⚠️ build with `nmake` and Visual Studio ([README#windows](https://github.com/pgvector/pgvector#windows)) | ✅ (tsvector + vector) | Excellent | ✅ overkill | [v0.8.7](https://github.com/pgvector/pgvector/tags). Only worth it if we already ran Postgres. |

**Pick SQLite + FTS5 + sqlite-vec.** Tens of thousands of turns is tiny for exact KNN. One file keeps conversation turns, summaries, core-memory facts (with ADD/UPDATE/DELETE history rows), FTS and vectors consistent inside one transaction. MemOS's local plugin ([README](https://github.com/MemTensor/MemOS)) and mnemonic-proxy ([README](https://github.com/lastreload/mnemonic-proxy)) both landed on SQLite FTS5 for local memory. Embeddings come from llama-server's `/v1/embeddings` on the 3070 ([README L1752](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1752)), so no embedding library is needed in-process. If sqlite-vec stalls, swap in LanceDB behind a small `VectorIndex` interface.

## Findings most likely to change the design

1. **llama-server already does budget forcing.** It reads `reasoning_budget_tokens` and `reasoning_budget_message` per request and has a live `reasoning_end` control endpoint. The governor becomes "observe + one control POST" rather than "abort + append `</think>` + resume via `/completion`". The resume path would lose llama-server's tool-call and reasoning parsing. ([server-common.cpp](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/server-common.cpp#L1671-L1686), [README](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1595-L1609))
2. **Hybrid SSM models cannot rewind without checkpoints.** Checkpoints are sparse (min step 8192 by default), so every mid-prompt edit in managed mode risks a full re-prefill. Slot layout must be append-only with volatile slots at the tail. Slot save files only carry checkpoints since 2026-10-08. The automatic `--cache-ram` prompt cache may make manual slot save/restore unnecessary. ([PR #26004](https://github.com/ggml-org/llama.cpp/pull/26004), [README L167-L171](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L167-L171), [PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391))
3. **"Claude-Code-style" means Anthropic `/v1/messages`, and llama-server serves it natively.** Pass each dialect through instead of translating. Translation layers are where LiteLLM lost tool-input and thinking deltas. ([README L1845](https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md#L1845), [#29491](https://github.com/BerriAI/litellm/issues/29491), [#29518](https://github.com/BerriAI/litellm/issues/29518))
4. **mem0 dropped UPDATE/DELETE in v2.** Several of our reference points have also moved: OpenMemory was removed, Open WebUI Pipelines is archived, and the Letta server is retired. Design the fact store's add/update/delete ourselves, or accept ADD-only plus ranking as mem0 did. ([mem0 v2.0.0](https://github.com/mem0ai/mem0/releases/tag/v2.0.0), [commit ea2ee075](https://github.com/mem0ai/mem0/commit/ea2ee075), [Pipelines](https://github.com/open-webui/pipelines), [Letta](https://github.com/letta-ai/letta))
5. **mnemonic-proxy already implements a large part of managed mode for llama-server.** It masks old tool outputs and reasoning with receipts, keeps a verbatim SQLite archive, injects a `recall` tool it answers itself, and saves slot state. Its measured result (86/100 vs 47/100 for a model-written summary in a 32K window) questions whether rolling *summaries* should be the main eviction strategy for coding sessions. ([README](https://github.com/lastreload/mnemonic-proxy))

## Sources

Project repositories and release pages (accessed 2026-11-28):
- llama.cpp: https://github.com/ggml-org/llama.cpp · server README at commit 115deee: https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/README.md · server-common.cpp: https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/tools/server/server-common.cpp · reasoning-budget.cpp: https://github.com/ggml-org/llama.cpp/blob/115deee8ecfbbacb1ab8a6137b62aac1f2f0724d/common/reasoning-budget.cpp · PRs #15293, #16391, #23971, #26004, #28869, #31374, #33043: https://github.com/ggml-org/llama.cpp/pulls · releases: https://github.com/ggml-org/llama.cpp/releases
- LiteLLM: https://github.com/BerriAI/litellm · custom_logger.py: https://github.com/BerriAI/litellm/blob/ccb97776b12b23392c77c0837d471b6dbcb3f5bd/litellm/integrations/custom_logger.py · hooks docs: https://docs.litellm.ai/docs/proxy/call_hooks · v1.111.0: https://github.com/BerriAI/litellm/releases/tag/v1.111.0 · issues #27492, #29491, #29518, #41049, #42366, #50748 · security: https://docs.litellm.ai/blog/security-update-march-2026 · https://osv.dev/vulnerability/PYSEC-2026-2
- Letta: https://github.com/letta-ai/letta · https://github.com/letta-ai/letta/releases/tag/0.16.8 · https://github.com/letta-ai/letta-code · https://github.com/letta-ai/letta-code/blob/120685984d8f132acc1fd93656a6b715a9e44a85/src/websocket/app-server-openai.ts · https://github.com/letta-ai/letta-code/releases/tag/v0.34.72
- mem0: https://github.com/mem0ai/mem0 · v2.0.0: https://github.com/mem0ai/mem0/releases/tag/v2.0.0 · v2.2.1: https://github.com/mem0ai/mem0/releases/tag/v2.2.1 · main.py, proxy/main.py, telemetry.py, vector_stores/ at commit cae3d8c · OpenMemory removal: https://github.com/mem0ai/mem0/commit/ea2ee075 · https://github.com/mem0ai/openmemory
- Zep: https://github.com/getzep/zep · Graphiti: https://github.com/getzep/graphiti · https://pypi.org/project/graphiti-core/
- Open WebUI: https://github.com/open-webui/open-webui · LICENSE · https://docs.openwebui.com/features/extensibility/plugin/functions/filter · Pipelines: https://github.com/open-webui/pipelines
- llama-swap: https://github.com/mostlygeek/llama-swap · https://github.com/mostlygeek/llama-swap/releases/tag/v277
- LocalAI: https://github.com/mudler/LocalAI · https://github.com/mudler/LocalAI/releases/tag/v5.0.1
- TabbyAPI: https://github.com/theroyallab/tabbyAPI
- Memobase: https://github.com/memodb-io/memobase · MemOS: https://github.com/MemTensor/MemOS · Cognee: https://github.com/topoteretes/cognee · LangGraph: https://github.com/langchain-ai/langgraph · LangMem: https://github.com/langchain-ai/langmem · https://pypi.org/project/langmem/
- mnemonic-proxy: https://github.com/lastreload/mnemonic-proxy · docs/engines.md · pyproject.toml · https://pypi.org/project/mnemonic-proxy/
- Headroom: https://github.com/headroomlabs-ai/headroom · https://github.com/headroomlabs-ai/headroom/releases/tag/v0.45.0
- KeepRoLLMing: https://github.com/danielebruneo/KeepRoLLMing · kiwi-mem: https://github.com/LucieEveille/kiwi-mem

Storage:
- sqlite-vec: https://github.com/asg017/sqlite-vec · https://github.com/asg017/sqlite-vec/releases/tag/v0.1.9 · https://pypi.org/project/sqlite-vec/#files · https://alexgarcia.xyz/blog/2024/sqlite-vec-hybrid-search/index.html · https://alexgarcia.xyz/sqlite-vec/go.html
- LanceDB: https://github.com/lancedb/lancedb · https://docs.lancedb.com/search/hybrid-search
- Chroma: https://github.com/chroma-core/chroma · https://docs.trychroma.com/cloud/search-api/overview
- Qdrant: https://github.com/qdrant/qdrant-client · https://github.com/qdrant/qdrant/releases/tag/v1.20.2
- DuckDB: https://duckdb.org/docs/2.0/core_extensions/vss.html · https://duckdb.org/docs/2.0/core_extensions/full_text_search.html · https://pypi.org/project/duckdb/
- pgvector: https://github.com/pgvector/pgvector

Language and framework:
- https://github.com/openai/openai-python/releases · https://github.com/openai/openai-node/releases · https://github.com/openai/openai-go/releases
- https://hono.dev/docs/helpers/streaming · https://github.com/fastify/fastify · https://github.com/oven-sh/bun/releases
- https://github.com/encode/httpx · https://github.com/sysid/sse-starlette · https://github.com/encode/uvicorn/blob/master/pyproject.toml
- https://github.com/WiseLibs/better-sqlite3 · https://github.com/ncruces/go-sqlite3 · https://github.com/mattn/go-sqlite3 · https://github.com/tmc/langchaingo
- https://pypi.org/project/tokenizers/

Discovery only (not relied on for claims): GitHub repository search on "memory proxy openai compatible", "context compression proxy llm", "context management proxy coding agent"; web search on the LiteLLM PyPI incident.
