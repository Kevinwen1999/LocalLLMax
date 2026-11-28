# Long conversations on small-context local LLMs

Nov 27, 2026 · @Kevin

## TL;DR

Don't try to make the model's window bigger. Build a context manager that keeps the window small and fills it with the right things on every turn. That is what MemGPT/Letta, mem0 and the big providers' compaction features all do, and it is the only approach that keeps prefill fast on local hardware.

The recommended stack has four parts:

1. **A fixed token budget per turn**, split into slots: system + persona, a pinned "core memory" block, a rolling summary, retrieved snippets, and the last few raw turns.
2. **Background memory jobs** that summarize old turns and extract facts into a small store (SQLite + a vector index), run after the reply is sent so the user never waits on them.
3. **L****Runtime tricks that make the budget cheaper**: prefix/KV caching so the stable part of the prompt is never recomputed, and 8-bit KV cache quantization so a bigger budget fits in memory.
4. **A thinking governor**: a hard cap on reasoning tokens, a loop detector that cuts thinking off when it repeats, and the sampler settings the model vendor recommends (no greedy decoding, mild presence penalty).

The providers you asked about serve long context with the same two ideas at data-center scale: never recompute a prefix you have already seen (prefix caching), and pack many users' requests into the GPU at once without wasting memory (paged KV cache + continuous batching). The details are in the provider section below.

## The problem

A small window is fast because prefill cost grows with prompt length, and attention cost grows faster than linearly. On a consumer GPU or a Mac, going from 4K to 32K tokens of prompt can turn a sub-second first token into many seconds, and the KV cache eats memory the weights need. So the window has to stay small, and the conversation has to be managed outside it.

Three things go wrong when a long chat meets a small window:

- **Truncation forgets.** Dropping the oldest turns loses names, decisions and instructions the user gave early on.
- **Stuffing degrades.** Even when a model accepts a long prompt, it uses facts in the middle of it poorly (the "lost in the middle" effect), so more context is not always better context.
- **Thinking consumes the window.** A reasoning model's chain of thought is output tokens that land in the same window. Small, quantized reasoning models are prone to repeating themselves, and once they loop they can fill the whole budget without ever answering. Quantization and greedy decoding make this worse.

## Memory-layer approaches (work with any model)

These sit outside the model and decide what goes into the prompt. They are the core of what you should build, because they work with llama.cpp, Ollama, LM Studio or vLLM unchanged.

| Approach | How it works | Strengths | Weaknesses |
| --- | --- | --- | --- |
| [MemGPT](https://arxiv.org/abs/2310.08560) / [Letta](https://docs.letta.com) | Treats the window like RAM and an external store like disk. The model gets tools to edit a pinned "core memory" block and to search "archival" and "recall" memory. When the window fills, old messages are evicted and summarized. | Proven design; the model itself decides what is worth remembering. | Needs reliable tool calling, which small models are shaky at. Extra LLM calls per turn add latency. |
| [mem0](https://github.com/mem0ai/mem0) ([paper](https://arxiv.org/abs/2504.19413)) | After each exchange, an LLM extracts candidate facts and decides to add, update or delete entries in a vector (optionally graph) store. Relevant facts are retrieved into the next prompt. | Small, focused prompts; reports big token and latency savings versus full-context replay. | Extraction quality depends on the model; facts lose nuance and ordering. |
| [Zep / Graphiti](https://arxiv.org/abs/2501.13956) | Builds a time-aware knowledge graph of entities and facts from the chat, so it can tell "used to" from "now". | Handles changing facts well. | More moving parts; heavier to run locally. |
| Rolling summarization | Keep the last N turns raw; fold older turns into a running summary, re-summarized as it grows. LangChain's summary-buffer memory is the classic version. | Simple, cheap, preserves the narrative. | Lossy and drifts over many rounds; specifics (numbers, code) get blurred. |
| RAG over chat history | Chunk and embed every past turn; at each turn retrieve the top-k chunks by similarity (plus recency) and insert them. The [Generative Agents](https://arxiv.org/abs/2304.03442) memory stream scores by recency, importance and relevance. | Exact recall of old details; no lossy rewriting. | Retrieval misses things phrased differently; needs a good small embedding model. |
| Prompt compression ([LLMLingua](https://arxiv.org/abs/2310.05736), [LongLLMLingua](https://arxiv.org/abs/2310.06839)) | A small model deletes low-information tokens from the context before it reaches the main model. | Up to several-fold compression with modest quality loss. | Another model to run; compressed text is ugly for caching. |

The combination that works best in practice is all three of summary, facts and retrieval: a short summary for narrative, extracted facts for things that must never be forgotten, and retrieval for exact quotes. [LongMemEval](https://arxiv.org/abs/2410.10813) is a good benchmark to test your system against.

## Model and runtime approaches (make each token cheaper)

These change how the inference engine stores and attends to context. They don't replace a memory layer, but they let you afford a larger budget at the same speed.

| Technique | What it does | Local support | Verdict |
| --- | --- | --- | --- |
| Prefix / KV cache reuse | Keeps the KV cache of the unchanged prompt prefix between turns, so only new tokens are prefilled. | llama.cpp server reuses the cache per slot (`cache_prompt`) and can save slots to disk; Ollama keeps the model warm; vLLM has automatic prefix caching. | **Biggest win.** Design prompts so the stable part comes first and never changes. |
| KV cache quantization ([KIVI](https://arxiv.org/abs/2402.02750)) | Stores keys and values in 8-bit or 4-bit instead of 16-bit. | llama.cpp `--cache-type-k q8_0 --cache-type-v q8_0` (needs flash attention); vLLM `kv_cache_dtype=fp8`. | Use q8\_0: about half the memory, little quality loss. q4 is riskier. |
| KV eviction ([H2O](https://arxiv.org/abs/2306.14048), [SnapKV](https://arxiv.org/abs/2404.14469)) | Drops cache entries for tokens that get little attention. | Mostly research code and some vLLM forks. | Promising, not plug-and-play yet. |
| [StreamingLLM](https://arxiv.org/abs/2309.17453) / attention sinks | Keeps the first few "sink" tokens plus a sliding window, so generation stays stable forever. | llama.cpp context shifting does a similar keep-first-N + slide. | Gives endless fluency, **not** memory: anything outside the window is gone. Good safety net only. |
| RoPE scaling / [YaRN](https://arxiv.org/abs/2309.00071) | Stretches positional encoding so a model trained on 32K can run at 128K. | llama.cpp `--rope-scaling yarn`; many Qwen models document YaRN. | Raises the ceiling but not speed. Irrelevant if you want a small window anyway. |
| Efficient attention ([GQA](https://arxiv.org/abs/2305.13245), [MLA](https://arxiv.org/abs/2405.04434), sliding-window, hybrid SSM) | Model architectures with smaller KV caches per token. | Choose models that have them (most modern open models use GQA). | A model-selection criterion, not something you build. |
| Speculative decoding ([Leviathan et al.](https://arxiv.org/abs/2211.17192)) | A tiny draft model proposes tokens, the main model verifies several at once. | llama.cpp `-md` draft model; vLLM. | Speeds up long thinking outputs 1.5 to 3x on suitable hardware. |

The practical rule: **cache reuse plus q8 KV cache** lets you run, for example, an 8K to 16K working window at roughly the latency you get from 4K today, because most of each turn's prompt is already cached.

## Fixing endless thinking loops

Loops come from three causes: greedy or near-greedy sampling, aggressive quantization of a small model, and no limit on how long it may think. Fix all three, in this order.

1. **Use the vendor's sampler settings.** Qwen3's model card, for example, says not to use greedy decoding in thinking mode and suggests temperature 0.6, top-p 0.95, top-k 20, and a presence penalty between 0 and 2 if you see endless repetition ([Qwen3 model card](https://huggingface.co/Qwen/Qwen3-8B)). Many loops disappear with this alone.
2. **Add a hard thinking budget.** Stream the output, count tokens inside the think block, and when the count passes the budget, stop generation, append the closing think tag plus a nudge such as "Considering the limited time, I'll answer now." and let the model continue from there. This is the "budget forcing" technique from the [s1 paper](https://arxiv.org/abs/2501.19393), and Qwen documents the same trick for its models. Scale the budget by task: 0 for chit-chat, around 512 for simple questions, 2K to 4K for hard ones.
3. **Detect loops and cut early.** Keep a rolling window of the last 200 or so thinking tokens and check for a repeated n-gram (for example the same 30-token run appearing 3 times), or for low compression ratio of recent text. On a hit, force the end of thinking as above. llama.cpp's DRY sampler (`--dry-multiplier`) penalizes repeated sequences and is designed for exactly this.
4. **Route thinking on or off per turn.** A tiny classifier (or a rule on message length and keywords) decides whether a turn needs reasoning at all. Most conversational turns don't, and Qwen3-style hybrid models accept `/think` and `/no_think` switches.
5. **Never put old thinking back into the context.** Strip previous turns' reasoning from the history; keep only final answers. Reasoning model vendors recommend this, and it saves most of the window.
6. **Prefer a higher-precision quant for reasoning.** If you can only afford a Q3 or Q2 model, consider a smaller model at Q5 or Q6 instead; low-bit quants loop noticeably more often (this is widely reported by users, not something I have a benchmark for).

## How big providers serve long context to millions of users

The short answer: they don't give each user a private model with a big memory. They share huge GPU clusters across thousands of concurrent requests, and they work hard to never compute the same thing twice. The main pieces:

- **Paged KV cache ([vLLM / PagedAttention](https://arxiv.org/abs/2309.06180)).** The KV cache is stored in fixed-size blocks like OS memory pages, instead of one contiguous buffer per request. This removes most fragmentation and lets many more requests share one GPU's memory.
- **Continuous batching.** Instead of waiting for a whole batch to finish, the scheduler adds and removes requests at every decoding step, so the GPU stays full. Decoding is memory-bound, so batching 100 users costs little more than serving one.
- **Prefix caching ([SGLang RadixAttention](https://arxiv.org/abs/2312.07104), vLLM automatic prefix caching).** The KV cache of a prompt prefix is kept and shared. Your system prompt, tool definitions and earlier conversation turns are a prefix of your next request, so only the new message is prefilled. This is what [Anthropic prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) and [OpenAI prompt caching](https://platform.openai.com/docs/guides/prompt-caching) expose as discounted "cached input tokens".
- **Tiered cache storage ([Mooncake](https://arxiv.org/abs/2407.00079)).** Moonshot's Kimi serving stack spills KV caches from GPU memory to CPU RAM and SSD across the cluster, so a returning conversation can reload its cache instead of recomputing it.
- **Disaggregated prefill and decode ([DistServe](https://arxiv.org/abs/2401.09670), [Splitwise](https://arxiv.org/abs/2311.18677)).** Prefill is compute-bound and decode is memory-bound, so they run on separate GPU pools and the KV cache is shipped between them. Long prompts no longer stall other users' token streams. [Chunked prefill (Sarathi-Serve)](https://arxiv.org/abs/2403.02310) is the single-machine version: long prompts are cut into chunks interleaved with decode steps.
- **Efficient kernels and architectures.** [FlashAttention](https://arxiv.org/abs/2205.14135), GQA/MLA, FP8 weights and KV caches, and tensor/sequence parallelism across many GPUs make a 200K or 1M token prefill feasible at all.
- **Context management in the product.** Even with a big window, long agent sessions are compacted: the oldest content is summarized or old tool results are cleared, and memory tools store notes outside the window. Anthropic describes this as [context editing and a memory tool](https://www.anthropic.com/news/context-management); Claude Code's auto-compact and ChatGPT's memory feature are the user-facing versions.

The takeaway for you: prefix caching and compaction scale down perfectly to a single machine. Paged attention and disaggregation only pay off with many concurrent users, so you can skip them unless you serve several people.

## Recommended architecture

Build a thin **context proxy**: an OpenAI-compatible server that sits between your chat app and llama.cpp or Ollama. Every app keeps working unchanged, and all the intelligence lives in the proxy. Use a small model (1B to 4B) for background memory jobs so they don't compete with the main model.

&#91;embedded content: context proxy architecture · 5 components\]

The user only waits on the top row. Everything on the bottom row happens after the reply is streamed, so memory upkeep never adds latency.

### The per-turn token budget

An example for an 8K window. The order matters: everything stable goes first and the history only grows by appending, so the engine's prefix cache covers almost the whole prompt each turn. Retrieved snippets change every turn, so they go last, just before the new message, where they invalidate nothing.

| Slot (in prompt order) | Tokens | Changes when | Cached? |
| --- | --- | --- | --- |
| System prompt, persona, tool definitions | 600 | Never | Yes |
| Core memory (pinned user facts, goals, instructions) | 400 | A fact is added or changed | Usually |
| Rolling summary of evicted turns | 600 | A batch of turns is evicted | Usually |
| Recent raw turns, thinking stripped | 2,500 | Appended every turn | Yes, except the new tail |
| Retrieved snippets from older history | 1,200 | Every turn | No |
| Current user message | up to 700 | Every turn | No |
| Reserve for output, including thinking | 2,000 | n/a | n/a |

### Build plan

1. **Proxy and governor (week 1).** FastAPI proxy with exact token counting from the model's tokenizer, a sliding window of recent turns, stripping of old thinking, the thinking budget and loop detector, and vendor sampler defaults. Turn on `cache_prompt` and q8\_0 KV cache in llama.cpp. This alone fixes the looping and keeps latency flat.
2. **Summary and core memory (week 2).** When the recent-turns slot overflows, evict the oldest chunk of turns, and in a background job fold it into the rolling summary and extract durable facts into core memory (mem0-style add, update, delete). Store everything in SQLite.
3. **Retrieval (week 3).** Embed every turn with a small embedding model (for example nomic-embed-text or bge-small through Ollama), store in sqlite-vec or LanceDB, and retrieve with hybrid vector + keyword search, boosted by recency. Retrieve on the user's new message and inject the top 3 to 5 snippets.
4. **Evaluation (ongoing).** Build a set of long scripted conversations with planted facts and ask about them later; add a subset of LongMemEval. Track recall accuracy, time to first token and loop rate. Tune slot sizes from the numbers.
5. **Optional: agentic memory.** If you move to a model with reliable tool calling, expose Letta-style tools (`remember`, `search_memory`) so the model can manage memory itself.

If you'd rather not build from scratch, [Letta](https://docs.letta.com) and [mem0](https://github.com/mem0ai/mem0) both run against local models through Ollama. They are a fast way to try the ideas before committing to your own proxy, though both make extra LLM calls per turn that you will feel on a small machine.

## Sources

These links come from my own knowledge of the literature and were not re-opened while writing, so check a figure against the source before you rely on it.

**Memory and context management**

- Packer et al., [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) (2023), and [Letta docs](https://docs.letta.com)
- Chhikara et al., [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413) (2025), and [mem0 on GitHub](https://github.com/mem0ai/mem0)
- Rasmussen et al., [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956) (2025)
- Park et al., [Generative Agents](https://arxiv.org/abs/2304.03442) (2023)
- Jiang et al., [LLMLingua](https://arxiv.org/abs/2310.05736) and [LongLLMLingua](https://arxiv.org/abs/2310.06839) (2023)
- Liu et al., [Lost in the Middle](https://arxiv.org/abs/2307.03172) (2023)
- Wu et al., [LongMemEval](https://arxiv.org/abs/2410.10813) (2024)
- Anthropic, [Managing context on the Claude Developer Platform](https://www.anthropic.com/news/context-management) (2025)

**KV cache and attention**

- Xiao et al., [StreamingLLM: Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) (2023)
- Peng et al., [YaRN: Efficient Context Window Extension](https://arxiv.org/abs/2309.00071) (2023)
- Liu et al., [KIVI: 2-bit KV cache quantization](https://arxiv.org/abs/2402.02750) (2024)
- Zhang et al., [H2O: Heavy-Hitter Oracle](https://arxiv.org/abs/2306.14048) (2023); Li et al., [SnapKV](https://arxiv.org/abs/2404.14469) (2024)
- Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245) (2023); DeepSeek-AI, [DeepSeek-V2 (MLA)](https://arxiv.org/abs/2405.04434) (2024)
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (2022)
- Leviathan et al., [Fast Inference via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (server cache reuse, KV cache types, DRY sampler, YaRN flags)

**Thinking control**

- Muennighoff et al., [s1: Simple test-time scaling (budget forcing)](https://arxiv.org/abs/2501.19393) (2025)
- Qwen, [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B) (sampler settings, thinking switches)

**Serving at scale**

- Kwon et al., [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) (2023)
- Zheng et al., [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) (2023)
- Zhong et al., [DistServe](https://arxiv.org/abs/2401.09670) (2024); Patel et al., [Splitwise](https://arxiv.org/abs/2311.18677) (2023)
- Agrawal et al., [Sarathi-Serve (chunked prefill)](https://arxiv.org/abs/2403.02310) (2024)
- Qin et al., [Mooncake: Kimi's KVCache-centric serving](https://arxiv.org/abs/2407.00079) (2024)
- [Anthropic prompt caching docs](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching); [OpenAI prompt caching docs](https://platform.openai.com/docs/guides/prompt-caching)
