# What happens when a thinking budget runs out mid-thought

Accessed: **2026-12-03**. Sources are primary where one exists: vendor API docs (platform.claude.com, developers.openai.com, Google AI Studio and Vertex AI docs, api-docs.deepseek.com, Alibaba Cloud Model Studio), model cards and chat templates on Hugging Face, the Qwen3 and Gemini 2.5 technical reports, inference-engine source and docs on GitHub, and arXiv papers. Claims I could not trace to a primary source are marked **unverified**. Statements marked *(derived)* are my reading of code or docs, not something a source says outright.

**The question.** When a reasoning model's thinking budget runs out mid-thought, how do vendors and inference stacks handle it? Does anything tell the answer phase that its thinking was cut short, so it can say its answer may be incomplete? Is this only a local-model problem?

**Why it's asked.** The thinking governor sends llama-server a reasoning budget (low 1024, medium 4096, high 12288 tokens, `config.py` L31) and the nudge `" Considering the limited time by the user, I have to give the solution based on the thinking directly now."` (`config.py` L40-42, sent as `reasoning_budget_message` in `governor.py` L139). A medium run was cut on the word "Option". The answer then went ahead confidently with contradictory numbers. Nothing told the user, and the model didn't flag that its answer rested on unfinished reasoning.

**Pinned versions** (all read 2026-12-03):

| Source | Pin |
|---|---|
| llama.cpp | release tag `b12835`, the binary the proxy runs. `LC/` below means `https://github.com/ggml-org/llama.cpp/blob/b12835/` |
| vLLM | `main` @ `eca2dfec` (latest release `v0.34.0`). `VL/` means `https://github.com/vllm-project/vllm/blob/eca2dfecd0621212c0fe37ea9954e42143ef2758/` |
| SGLang | `main` @ `41b48d9d` (latest release `v0.5.23`). `SG/` means `https://github.com/sgl-project/sglang/blob/41b48d9d3fe649504e75db5e59033cb7cecb669b/` |
| Ollama | `main` @ `e0e73013` (latest release `v0.40.20`) |
| LM Studio docs | `lmstudio-ai/docs` @ `8c7159be` (2026-10-20) |
| Qwen3.8-27B card and template | HF commit `37561816` (2026-11-07) |

---

## Summary

| # | Question | One-line answer | Status |
|---|----------|-----------------|--------|
| 1 | Qwen's guidance | The nudge phrase comes from the **Qwen3 technical report** (§4.3, "Thinking Budget"), and Qwen's quickstart docs show it as a two-pass recipe. Qwen says answering from partial thinking "is not explicitly trained but emerges naturally" from Thinking Mode Fusion. Nothing from Qwen says the answer should acknowledge the cut. The Qwen3.5/3.6/3.8 cards don't mention a thinking budget at all. Alibaba's hosted API has `thinking_budget`: "Once the limit is reached, the model immediately starts generating the response." | Confirmed |
| 2 | Anthropic | Legacy `budget_tokens` is "a target rather than a strict cap", and the budget value is rendered into the prompt, so the model sees it. It is removed on 4.7+ models. Current models use adaptive thinking plus `effort`, which is "a behavioral signal, not a strict token budget". `max_tokens` is the only hard limit: hitting it stops with `stop_reason: "max_tokens"`, and Anthropic never forces an answer. Task budgets (beta) give the model a **running countdown** so it can "finish gracefully". | Confirmed |
| 3 | OpenAI | Only `reasoning.effort`. There is no thinking cap. `max_output_tokens` is hard: the response gets `status: "incomplete"` with `incomplete_details.reason: "max_output_tokens"`, and "this might occur before any visible output tokens are produced". OpenAI recommends reserving at least 25,000 tokens. Nothing says reasoning is ever force-stopped and answered anyway. | Confirmed |
| 4 | Google Gemini | Gemini 2.5 `thinkingBudget` is a "**soft limit**", and "the actual number of thinking tokens generated might vary slightly". Gemini 3+ uses `thinking_level`, discrete tiers. `max_output_tokens` is a "hard cutoff enforced by the infrastructure"; when it is hit during thinking the result is `MAX_TOKENS` or `incomplete`, with truncated or empty output. | Confirmed (training method **unverified**) |
| 5 | DeepSeek | The current API has `reasoning_effort` `low/high/max` (default `high`) and no token budget. `max_tokens` defaults to 64K in thinking mode, and hitting it gives `finish_reason: "length"`. Open-weight R1 has no budget mechanism of its own; engines add one. | Confirmed (older R1 docs are now 404) |
| 6 | Papers | s1 budget forcing appends the end-of-thinking delimiter plus "Final Answer:" to make the model give its "current best answer". Later work trains models to cope with or avoid cuts: Elastic Reasoning, L1, ThinkPrune, Nemotron Nano 2. "Broken Chains" (2026) finds a truncated CoT can score **far below no CoT at all**. | Confirmed |
| 7 | Inference stacks | **llama.cpp**: a hard cut at exactly N tokens (it waits only for a complete UTF-8 character), then forces `message + </think>`. **vLLM**: forces `reasoning_end_str`, and its docs suggest a Qwen-style transition phrase. **SGLang**: hard caps that force `\n</think>` with no message. **Ollama**: named levels only, with `budget_tokens` "accepted but not enforced". **LM Studio**: `reasoning` off/low/medium/high/on and no token budget. | Confirmed |
| 8 | Signalling to the client | **No API marks "the answer was produced from cut-off thinking".** Hosted APIs signal only *output-cap* truncation (`max_tokens`, `incomplete`, `MAX_TOKENS`, `length`). The engines that force an answer report a normal stop. The nearest precedent is Anthropic's progress-update text "This part of the response was interrupted before it finished." | Confirmed (absence) |

**Short answer.** There is no standard way, and nobody tells the answer phase to caveat. Hosted vendors mostly avoid the problem: they train or prompt the model to budget its own thinking (soft budgets, effort levels, a visible countdown), and they let the only hard limit truncate the response and *say so* rather than force an answer. Forced answers from cut-off thinking are a Qwen-family and open-weight-serving pattern: Qwen's own recipe, Alibaba's hosted `thinking_budget`, llama.cpp, vLLM, SGLang, TensorRT-LLM and Nemotron. So hosted Qwen faces exactly LocalLLMax's problem, and the other hosted APIs face its cousin: hitting the output cap mid-thought, which they signal.

---

## Q1. Qwen3 / Qwen3.5+ guidance and the origin of the phrase

**Origin.** The phrase is from the Qwen3 technical report, arXiv [2505.09388v1](https://arxiv.org/html/2505.09388v1), §4.3 "Thinking Mode Fusion", paragraph "Thinking Budget":

> "once the model learns to respond in both non-thinking and thinking modes, it naturally develops the ability to handle intermediate cases—generating responses based on incomplete thinking. … when the length of the model's thinking reaches a user-defined threshold, we manually halt the thinking process and insert the stop-thinking instruction: "Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n". After this instruction is inserted, the model proceeds to generate a final response based on its accumulated reasoning up to that point. It is worth noting that this ability is **not explicitly trained** but emerges naturally as a result of applying Thinking Mode Fusion."

- **Training.** Thinking Mode Fusion (stage 3) is SFT on a mix of full-thinking samples and empty-`<think></think>` samples ([§4.3, Table 9](https://arxiv.org/html/2505.09388v1)). Truncated-thinking samples are **not** described. The report also says "models capable of handling both modes proficiently perform consistently well under different thinking budgets" (§4.3, intro).
- **Robustness evidence.** §4.7 "The Effectiveness of Thinking Budget": "Qwen3 demonstrates scalable and smooth performance improvements correlated to the allocated thinking budget" (Figure 2, Qwen3-235B-A22B on math, code and STEM). That shows accuracy rises with budget. It says nothing about answer quality or honesty right at the cut. Appendix A.1.1 used an 8192-token budget for RULER "to mitigate overly verbose reasoning".
- **Acknowledging truncation.** Nothing in the report, the [Qwen3 blog](https://qwenlm.github.io/blog/qwen3/) or the [QwenLM/Qwen3 README](https://github.com/QwenLM/Qwen3) says the answer should acknowledge it. The phrase itself does the opposite: it is written in the model's voice, blames the user's time, and tells the model to "give the solution … directly now". It is a commit-to-an-answer instruction, not a hedge instruction *(derived)*.

**Qwen's docs recipe.** The [Qwen quickstart, "Thinking Budget"](https://qwen.readthedocs.io/en/latest/getting_started/quickstart.html#thinking-budget) section:
- It says budget control is **not in the open-source frameworks** and is offered through the Alibaba Cloud Model Studio API.
- It approximates the feature with Transformers in two passes. Generate up to the budget. If there is no `</think>`, append the early-stopping text ("Considering the limited time by the user, I have to give the solution based on the thinking directly now." plus `</think>`), then generate the rest.
- It recommends budgets "above 1024 tokens" for meaningful gains.

**Alibaba's hosted API.** [Model Studio "Deep thinking" → Limit Thinking Length](https://www.alibabacloud.com/help/en/model-studio/deep-thinking) says `thinking_budget` sets "the maximum number of tokens for the reasoning process" and "Once the limit is reached, the model immediately starts generating the response."
- The page gives no response field or finish reason that marks the cut, and it doesn't say what text, if any, is injected. The server-side mechanism is **unverified**, though it is plausibly the report's phrase.
- So the hosted Qwen API has the same hard-cut behaviour as LocalLLMax. This is not only a local problem.

**Qwen3.5 / 3.6 / 3.8 cards.**
- None mentions a thinking budget, budget forcing or the phrase (grep of the README at [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B), [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) and [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)).
- The Qwen3.8 card's only related guidance: for "frameworks that support separate token limits for internal reasoning and final outputs", allow 262,144 reasoning and 131,072 final-response tokens ([card, Best Practices §2](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices)).
- The Qwen3.8 depth control is **`reasoning_effort`** (`xhigh` default, `medium`, `low`), with the tip that lower effort "can also lead to insufficient analysis, more failures, and repeated retries" ([card, Quickstart](https://huggingface.co/Qwen/Qwen3.8-27B)).

**How Qwen3.8 tells the model its effort.** The template writes the effort level into the **system message** ([chat_template.jinja L45-L57](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja)):
- `xhigh`: "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
- `low`: "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
- `medium`: no text.
- The default when `reasoning_effort` is absent is `xhigh` (`reasoning_effort|default('xhigh')`, L47).

**Relevance to LocalLLMax** *(derived; verify with `/apply-template`)*:
- The governor consumes `reasoning_effort` and doesn't forward it (`governor.py` L156-L164, ADR 0002).
- So every thinking request renders the **xhigh** instruction: "think carefully … validate key assumptions, consider plausible alternatives".
- The model is told to be thorough and then cut at 1024/4096/12288 tokens. Nothing tells it the budget is small.

**SGLang's claim about the official Qwen3 template is contradicted.** SGLang's docs say a `chat_template_kwargs.thinking_budget` hint works because "the official Qwen3 template does" define it ([SG/docs/docs/advanced_features/thinking_budget.mdx L32](https://github.com/sgl-project/sglang/blob/41b48d9d3fe649504e75db5e59033cb7cecb669b/docs/docs/advanced_features/thinking_budget.mdx)). The `Qwen/Qwen3-32B` `tokenizer_config.json` chat template and the Qwen3.8-27B `chat_template.jinja` contain no `thinking_budget` variable (grep, 2026-12-03). I found no evidence for SGLang's claim.

## Q2. Anthropic

**Extended thinking (`budget_tokens`, legacy)** ([Extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)):
- **A target, not a hard cut.** "The budget is a target rather than a strict cap. Actual token usage varies with the task, and Claude might stop reasoning well before the budget is exhausted; `max_tokens` remains the hard ceiling on total output" (§"Budget rules and tuning"). The minimum is 1,024, and the budget must be less than `max_tokens`.
- **The model sees the budget.** "changing `budget_tokens` between requests invalidates cache breakpoints … because the budget value is rendered into the prompt" (§"Prompt caching in manual mode"). Also: "When thinking is active, the API automatically includes a specialized system prompt" ([Steering thinking → Pricing](https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost#pricing)). So the budget is guidance the model reads, not an external cut *(derived from "rendered into the prompt")*.
- **Removed.** It is deprecated on Opus 4.6 and Sonnet 4.6. "Claude 4.7 and later models do not support it and reject requests that use it, returning a 400 error" (page banner; [troubleshooting table](https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting)).

**Adaptive thinking and effort.**
- "Claude's thinking is adaptive: the model evaluates each request and determines whether to think and how much" ([Steering thinking](https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost)).
- "Effort is a behavioral signal, not a strict token budget" ([Effort → Effort levels](https://platform.claude.com/docs/en/build-with-claude/effort#effort-levels)).
- Cost control: "You don't set a thinking token budget. … `max_tokens` is a hard cap on total output … Claude never generates past it. … `effort` is soft guidance" ([Steering thinking → Cost control](https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost#cost-control)).
- The effort level is also rendered into the prompt (same page, §Prompt caching).

**At `max_tokens`.**
- "The response ends with `stop_reason: "max_tokens"`, often with a truncated or missing text block … because thinking tokens count toward `max_tokens`" ([Troubleshooting → The response stops with `stop_reason: "max_tokens"`](https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting)). The fix offered is to raise `max_tokens` or lower effort.
- There is no forced answer: the response just stops.
- Thinking spend is reported in `usage.output_tokens_details.thinking_tokens`.

**Task budgets (beta `task-budgets-2026-03-13`).** This is the closest thing to "tell the model its budget" ([Task budgets](https://platform.claude.com/docs/en/build-with-claude/task-budgets)):
- "The model receives a running countdown and uses it to prioritize work and finish gracefully". One stated use is when "you want the model to finish gracefully (summarize findings, report progress) as it approaches the budget rather than cutting off mid-action."
- The countdown is "injected server-side" and "visible only to the model". The response carries no remaining-budget field.
- The budget is "advisory, not enforced". `max_tokens` remains the hard cap.
- Warning: "A budget that is too small for the task can cause refusal-like behavior … stop early with a partial result."

**A truncation marker exists, but only for tool loops.** When a response stops on `max_tokens` (or similar) soon after a tool call, the last block can be a progress-update block whose text is exactly "This part of the response was interrupted before it finished." ([Thinking → Progress updates between tool calls](https://platform.claude.com/docs/en/build-with-claude/thinking#progress-updates)). It is the only vendor text I found that tells a reader "this was cut".

## Q3. OpenAI reasoning models

From the [Reasoning models guide](https://developers.openai.com/api/docs/guides/reasoning) (moved from platform.openai.com):

- **`reasoning.effort`.** Values "are model-dependent and can include `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, and `max`". Defaults are model-dependent; `gpt-5.5` defaults to `medium`. There is no thinking-token budget parameter.
- **`max_output_tokens`** limits "the total number of tokens the model generates, including reasoning tokens."
- **What happens at the limit** (§"Allocating space for reasoning"): "If the generated tokens reach the context window limit or the `max_output_tokens` value you've set, you'll receive a response with a `status` of `incomplete` and `incomplete_details` with `reason` set to `max_output_tokens`. This might occur before any visible output tokens are produced."
- The example code prints "Ran out of tokens during reasoning" in that case.
- **Reserve.** "OpenAI recommends reserving at least 25,000 tokens for reasoning and outputs" when starting out.
- **Forced answer?** The guide never describes force-stopping reasoning and then answering. The cap truncates and is reported.
- **Open weights (gpt-oss).** Effort is set by a line in the system message ("Reasoning: high"), and "The gpt-oss models were trained on the harmony response format" ([openai/harmony README](https://github.com/openai/harmony)). This tells the model its effort up front. Nothing about truncation is documented.

## Q4. Google Gemini

**Gemini 2.5 `thinkingBudget`** ([Vertex AI, Thinking](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking)):
- It "sets a soft limit on the number of tokens the model can use during internal reasoning". "The thinking budget is a *soft limit*. The actual number of thinking tokens generated might vary slightly."
- Ranges: 2.5 Flash 1-24,576, 2.5 Pro 128-32,768, Flash-Lite 512-24,576. `-1` means dynamic; `0` turns thinking off on Flash and Flash-Lite. Pro can't turn thinking off.
- The API reference describes it as "The number of thoughts tokens that the model should generate" ([API reference, ThinkingConfig](https://aistudio.google.com/api-reference/generate-content)).

**Gemini 3+ `thinking_level`.** Discrete tiers (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, `XHIGH` on some Gemini 4 models). The docs describe them qualitatively and give no token guarantee ([Vertex AI](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking); [AI Studio, Thinking](https://aistudio.google.com/docs/thinking)).

**At the cap.**
- `max_output_tokens` "acts as a hard cutoff enforced by the infrastructure without changing how the model allocates its thinking budget".
- If the cap is hit while thinking, generation "stops with status "incomplete" and returns truncated or empty output" ([AI Studio](https://aistudio.google.com/docs/thinking)), or with "`finish_reason: MAX_TOKENS` and returns truncated or empty output" ([Vertex](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking)).
- Both pages recommend lowering the level or budget, not the cap.

**Training.** The [Gemini 2.5 report](https://arxiv.org/html/2507.06261v1) (§2.5 "Thinking") says only "the model decides for itself how long to think", that the budget constrains "the model to respond within a desired number of tokens", and that accuracy scales with budget (Figure 4). It doesn't say how the budget is enforced or trained. **Unverified** whether Gemini is ever hard-cut and forced to answer. The "soft limit … might vary slightly" wording suggests a trained or steered model rather than a forced `</think>` *(derived)*.

## Q5. DeepSeek

- **Current API (V4-era).** `reasoning_effort` `low`/`high`/`max` (`none` disables thinking); "The default effort is `high`".
- Other names map onto these: minimal→low, medium and xhigh→high, ultra→max ([Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode.md)). There is no thinking-token budget.
- `max_tokens` defaults to "8K in non-thinking mode, 64K in thinking mode (128K with `reasoning_effort` set to `max`)". `finish_reason` is "`length` if the maximum number of tokens specified in the request was reached" ([Create chat completion](https://api-docs.deepseek.com/api/create-chat-completion.md)). No field marks truncated reasoning specifically.
- **R1 / V3.x history.** The old `deepseek-reasoner` guide (`/guides/reasoning_model`) now returns 404. Its content (max_tokens including CoT, with no effort control) is **unverified** from a primary source today.
- Open-weight R1 has no budget mechanism of its own. SGLang ships `DeepSeekR1ThinkingBudgetLogitProcessor` ([SG/python/sglang/srt/sampling/custom_logit_processor.py L193](https://github.com/sgl-project/sglang/blob/41b48d9d3fe649504e75db5e59033cb7cecb669b/python/sglang/srt/sampling/custom_logit_processor.py)).

## Q6. Papers

| Paper | What it says about cut-off thinking |
|---|---|
| **s1: Simple test-time scaling** ([arXiv 2501.19393](https://arxiv.org/html/2501.19393), §3.1) | Budget forcing caps thinking "by simply appending the end-of-thinking token delimiter and optionally "Final Answer:"" to "make the model provide its current best answer". It extends thinking by suppressing the delimiter and appending "Wait". Capping at about 30K tokens did slightly *better* than no cap, because it "allows the model to finish with a best guess when stuck in an infinite loop" (Table 2). Scaling "eventually flattens out" (§6.2). The answer is not told it was cut. |
| **Broken Chains** ([arXiv 2602.14444](https://arxiv.org/abs/2602.14444), Feb 2026) | Directly relevant: "truncated reasoning can hurt". DeepSeek-V3.2 scored 53% with no reasoning but 17% with CoT truncated at a 50% budget. OpenAI and DeepSeek models fell to 7-27% at a 30% budget, while Grok held 80-90%. Robustness is model-dependent, and the authors conclude incomplete chains "actively mislead". |
| **Elastic Reasoning** ([arXiv 2505.05315](https://arxiv.org/abs/2505.05315)) | Separate thinking and solution budgets. A "budget-constrained rollout strategy" in GRPO "teaches the model to reason adaptively when the thinking process is cut short". At test time it "prioritizes the completeness of solution segments". This is the training fix for the forced-cut pattern. |
| **L1 / LCPO** ([arXiv 2503.04697](https://arxiv.org/abs/2503.04697)) | RL that trains a model to satisfy "a length constraint given in its prompt": the budget is told up front and the model is trained to obey it. |
| **ThinkPrune** ([arXiv 2504.01296](https://arxiv.org/abs/2504.01296)) | RL with a token limit "beyond which any unfinished thoughts and answers will be discarded, resulting in a zero reward". The model learns to finish inside the limit rather than to answer from a cut. |
| **Reasoning Models Know When They're Right** ([arXiv 2504.05419](https://arxiv.org/abs/2504.05419)) | Hidden states encode intermediate-answer correctness. A probe-driven early exit saves 24% of tokens without loss. A cut at a fixed count ignores that signal. |
| **Read Your Own Mind** ([arXiv 2505.23845](https://arxiv.org/abs/2505.23845), EMNLP 2025 workshop) | R1-32B is overconfident when answering without reasoning. Verbal confidence becomes useful only after explicit exploration: "self-reported confidence is trustworthy only after such exploration". This means a model answering from cut-off thinking may be poor at judging its own uncertainty. |
| **Nemotron Nano 2** ([arXiv 2508.14444v3](https://arxiv.org/html/2508.14444v3)) | "About 5% of the data contained deliberately truncated reasoning traces" (§1). These were examples "where reasoning traces were abruptly truncated to 1–2k tokens while preserving the final answer" (§3.2). The report says truncated training stopped the model stuffing extra content into the answer to compensate and kept small-budget responses well-formed (§3.4). Unlike Qwen3, the cut is trained, but toward a normal answer, not a caveat. |

I found no paper that trains or tests a model to *flag* in its answer that its reasoning was cut short.

## Q7. Inference stacks

| Stack | Budget control | How thinking ends | Message injected? | Client signal |
|---|---|---|---|---|
| **llama.cpp** `b12835` | CLI `--reasoning-budget N` ("-1 for unrestricted, 0 for immediate end, N>0 for token budget"). Request `reasoning_budget_tokens` (alias `thinking_budget_tokens`). Chat routes only ([LC/tools/server/README.md L244-L245](https://github.com/ggml-org/llama.cpp/blob/b12835/tools/server/README.md#L244-L245); [LC/tools/server/server-common.cpp L1672-L1684](https://github.com/ggml-org/llama.cpp/blob/b12835/tools/server/server-common.cpp#L1672-L1684)) | A sampler counts tokens after the start tag. At 0 remaining it moves to FORCING, waiting only until the last token's UTF-8 is complete. It does not wait for a word, line or sentence end ([LC/common/reasoning-budget.cpp L96-L135](https://github.com/ggml-org/llama.cpp/blob/b12835/common/reasoning-budget.cpp#L96-L135)). It then masks every logit except the next forced token ([L171-L191](https://github.com/ggml-org/llama.cpp/blob/b12835/common/reasoning-budget.cpp#L171-L191)) | Optional `--reasoning-budget-message` / `reasoning_budget_message`, "message injected before the end-of-thinking tag" (default none). The server tokenizes it and prepends it to the end tag ([LC/tools/server/server-schema.cpp L394-L397](https://github.com/ggml-org/llama.cpp/blob/b12835/tools/server/server-schema.cpp#L394-L397)). `/v1/chat/completions/control` `reasoning_end` forces the same sequence ([server-context.cpp L3089-L3098](https://github.com/ggml-org/llama.cpp/blob/b12835/tools/server/server-context.cpp#L3089-L3098); [reasoning-budget.cpp L296+](https://github.com/ggml-org/llama.cpp/blob/b12835/common/reasoning-budget.cpp#L296)) | None. No budget state reaches the response (grep of `server-task.cpp` / `server-context.cpp` for budget output) *(derived)*. The message is visible inside `reasoning_content`. |
| **vLLM** (`thinking_token_budget`) | Sampling param ([VL/vllm/sampling_params.py L435](https://github.com/vllm-project/vllm/blob/eca2dfecd0621212c0fe37ea9954e42143ef2758/vllm/sampling_params.py#L435)), on Chat, Responses and the Anthropic route (Anthropic `budget_tokens` is mapped to it, [docs L449](https://github.com/vllm-project/vllm/blob/eca2dfecd0621212c0fe37ea9954e42143ef2758/docs/features/reasoning_outputs.md#L449)). Needs `--reasoning-parser`. Added by PR [#20859](https://github.com/vllm-project/vllm/pull/20859) "limit thinking tokens (hard limit)", merged 2026-03-24, and for Model Runner V2 by [#46727](https://github.com/vllm-project/vllm/pull/46727) (2026-08-07) | "Once the reasoning token count reaches the configured `thinking_token_budget`, vLLM forces the model to produce `reasoning_end_str`" ([docs/features/reasoning_outputs.md L267-L290](https://github.com/vllm-project/vllm/blob/eca2dfecd0621212c0fe37ea9954e42143ef2758/docs/features/reasoning_outputs.md#L267-L290)) | Yes, if configured. "`reasoning_end_str` can include a transition phrase … `"I have to give the solution based on the reasoning directly now.</think>"` … making the reasoning termination more natural" (L290). This is the Qwen phrase, trimmed | None found. Tests assert only that the reasoning length equals the budget and that content is non-empty ([tests/entrypoints/openai/chat_completion/test_thinking_token_budget.py](https://github.com/vllm-project/vllm/blob/eca2dfecd0621212c0fe37ea9954e42143ef2758/tests/entrypoints/openai/chat_completion/test_thinking_token_budget.py)) |
| **SGLang** | Three ways ([SG/docs/docs/advanced_features/thinking_budget.mdx](https://github.com/sgl-project/sglang/blob/41b48d9d3fe649504e75db5e59033cb7cecb669b/docs/docs/advanced_features/thinking_budget.mdx)): (1) template hints, "not token guarantees" (L36); (2) `--enable-strict-thinking` with `max_thinking_tokens` or `custom_params.thinking_budget`, server-wide `SGLANG_MAX_THINK_TOKENS` (L58); (3) a custom logit processor | Strict: "the vocab mask allows only the `</think>` token sequence, so the cap is exact" (L56). Processor: "first forces a newline token, then forces `</think>`" (L129; [custom_logit_processor.py L161-L173](https://github.com/sgl-project/sglang/blob/41b48d9d3fe649504e75db5e59033cb7cecb669b/python/sglang/srt/sampling/custom_logit_processor.py)). The docs themselves say a working cap ends thinking "exactly at the budget, usually mid-sentence" (L164) | No | None documented |
| **TensorRT-LLM** | A `thinking_budget` module that forces the reasoning end sequence once the budget is spent (seen in [search results for its source](https://nvidia.github.io/TensorRT-LLM/latest/_modules/tensorrt_llm/llmapi/thinking_budget.html); **not read in full**) | Forced end sequence | **Unverified** | **Unverified** |
| **NVIDIA Nemotron client recipe** | `reasoning_budget`, which "will attempt to end the reasoning trace at the next newline … If no newline is encountered within 500 tokens, it will abruptly end the reasoning trace at `reasoning_budget + 500`" ([Nemotron-3-Nano card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)) | Two-pass client: appends `".\n</think>\n\n"` | No (just a period) | None |
| **Ollama** `v0.40.20` | `think`: boolean or a named level (`low`/`medium`/`high`/`max`) ([docs/api.md L48](https://github.com/ollama/ollama/blob/e0e730131950d51c7a75b4381237212d9d1652e1/docs/api.md#L48)). "Numbers are not supported" ([docs/capabilities/thinking.mdx L44](https://github.com/ollama/ollama/blob/e0e730131950d51c7a75b4381237212d9d1652e1/docs/capabilities/thinking.mdx#L44)). The Anthropic-compat page says "`budget_tokens` accepted but not enforced" ([docs/api/anthropic-compatibility.mdx L404](https://github.com/ollama/ollama/blob/e0e730131950d51c7a75b4381237212d9d1652e1/docs/api/anthropic-compatibility.mdx#L404)) | Not cut, only level hints | n/a | n/a |
| **LM Studio** | REST `reasoning`: `"off" \| "low" \| "medium" \| "high" \| "on"` ([1_developer/2_rest/chat.md L142-L145](https://github.com/lmstudio-ai/docs/blob/8c7159be3ffe364af10aa8ae6f5a7570e9402089/1_developer/2_rest/chat.md)). Responses API `reasoning.effort` (gpt-oss). No token budget documented | Not cut | n/a | Reports `reasoning_output_tokens` only |

**History.** Before PR [#20297](https://github.com/ggml-org/llama.cpp/pull/20297) (merged 2026-03-11), llama.cpp's `--reasoning-budget` accepted only `-1` or `0`. At `b7990`: "currently only one of: -1 for unrestricted thinking budget, or 0 to disable thinking". The PR body calls the old flag "just a stub" and introduces `--reasoning-budget-message` "to inform the model the reasoning was terminated due to budget constraints, i.e. " ... reasoning budget exceeded" or "... okay, now let's answer."". That example wording ("reasoning budget exceeded") is closer to an honest signal than Qwen's phrase. [#28869](https://github.com/ggml-org/llama.cpp/pull/28869) later made forced ends emit `\n</think>` for qwen3-coder-style templates (see `llama-cpp-qwen35-runtime-facts.md`, Q7).

**What LocalLLMax already does** *(derived from source)*:
- The governor detects a budget cut by finding the nudge in the streamed reasoning and logs it (`governor.py` L331-L336, `BUDGET_REACHED_LOG`).
- A loop-detector stop uses the same nudge via `reasoning_end`.
- Neither reaches the client except as the nudge text inside `reasoning_content`.

## Q8. Signalling truncation to the client

| API | Signal when thinking is cut | What the signal actually means |
|---|---|---|
| Anthropic | `stop_reason: "max_tokens"`. In tool loops, a progress-update block "This part of the response was interrupted before it finished." | Output cap hit. No answer is forced |
| OpenAI Responses | `status: "incomplete"`, `incomplete_details.reason: "max_output_tokens"` | Output cap hit, possibly with no visible output |
| Gemini | `finishReason: MAX_TOKENS` / status `incomplete` | Output cap hit; truncated or empty output |
| DeepSeek | `finish_reason: "length"` | Output cap or context limit hit |
| Alibaba Qwen `thinking_budget` | None documented | The answer was forced after a cut |
| llama.cpp / vLLM / SGLang | None (a normal stop) *(derived)* | The answer was forced after a cut |

**Nobody marks "this answer was generated from thinking the budget cut off".** Every hosted signal is about the output cap, where the vendor refuses to fake an answer. The stacks that do fake an answer report a normal stop. Reasoning token counts (`thinking_tokens`, `reasoning_tokens`, `thoughtsTokenCount`, `reasoning_output_tokens`) let a client *infer* a cut when the count equals the budget, but none labels it.

---

## Synthesis

### (a) Is there a standard way?

No. There are three patterns, and none tells the answer phase to caveat.

1. **Hard cut plus an injected transition phrase, then a forced answer.**
   - Who: Qwen's own recipe and Alibaba's hosted `thinking_budget`, llama.cpp (`--reasoning-budget-message`), vLLM (`reasoning_end_str`), SGLang and Nemotron (no phrase, just `</think>`), and the s1 paper ("Final Answer:").
   - The phrase, where there is one, tells the model to *commit*, not to hedge.
   - Quality right at the cut is the model's problem. Qwen3 says the ability "emerges"; Nemotron trains on ~5% truncated traces; Elastic Reasoning trains for it with RL.
2. **A soft budget or effort level the model sees and is trained to respect.**
   - Anthropic `budget_tokens` ("a target", rendered into the prompt), adaptive thinking plus `effort` ("a behavioral signal"), and task budgets (a visible countdown, "finish gracefully").
   - OpenAI `reasoning.effort`, Gemini 2.5 `thinkingBudget` ("soft limit") and Gemini 3 `thinking_level`, DeepSeek `reasoning_effort`.
   - Open weights: gpt-oss "Reasoning: high", the Qwen3.8 `reasoning_effort` system text, and L1-style length prompts.
3. **No thinking budget, only an output cap that truncates and reports it.**
   - Every hosted API: `max_tokens` / `incomplete` / `MAX_TOKENS` / `length`.
   - The response may have no visible answer at all, but the client knows.

### (b) Hosted training vs local hard cuts

Mostly yes, with one big exception.
- **Anthropic, OpenAI, Google and DeepSeek** don't force an answer from cut-off thinking. They steer the model with soft, visible budgets or effort and let the hard cap truncate honestly. Anthropic says outright that budgets are targets and effort is soft; Google calls its budget a "soft limit". OpenAI's guide never describes a forced stop.
- **Alibaba's hosted Qwen API is the exception.** It does the same hard cut as LocalLLMax ("Once the limit is reached, the model immediately starts generating the response"), with no documented signal. So the problem isn't purely local: it belongs to the forced-answer pattern, which the Qwen family and every open-weight engine adopted.
- **Local stacks do hard cuts because it is the only lever they have.** A sampler can mask logits; it can't retrain the model to pace itself. Qwen3.8's only trained-for control is `reasoning_effort`.
- **The forced answer can be worse than no thinking.** Broken Chains: 53% to 17% on DeepSeek-V3.2 with a 50% cut. Read Your Own Mind: self-confidence is unreliable without enough exploration. So the confident-but-contradictory answer the user saw is the expected failure mode, not a fluke.

### (c) Options for LocalLLMax (not implemented; trade-offs)

These are ordered roughly by cost, and they combine.

1. **Reword the nudge so the answer is asked to own the cut.** Example: " I'm out of thinking time, so I'll answer from what I have and say plainly which parts I didn't finish checking."
   - *For:* one config change (`budget_message`). It stays in the model's voice, which is where Qwen's phrase sits. llama.cpp's own PR proposes wording like "reasoning budget exceeded".
   - *Against:*
     - Qwen3's emergent ability was demonstrated with Qwen's exact phrase. A new wording is off-distribution and may be ignored, or may make the answer over-hedge.
     - Read Your Own Mind suggests the model's judgement of what it didn't check may itself be poor.
     - The edges must keep the cache invariants in `config.py` L33-L39: a leading space and no trailing newline.
     - The governor finds a cut by searching for this exact text (`governor.py` L333).
   - Needs an A/B on the eval set that measures both accuracy and whether caveats appear.
2. **Surface a "thinking truncated" flag to the client.** The governor already knows (`BUDGET_REACHED_LOG` and `LOOP_ENDED_LOG`).
   - Options:
     - A non-standard field on the final chunk or message, e.g. `localllmax: {thinking_ended: "budget" | "loop", level, budget_tokens}`.
     - An SSE comment line.
     - A visible footer appended to `content`.
   - Headers won't work for streams: the cut happens after headers are sent.
   - *For:* this is honest regardless of what the model does, and nothing in the industry does it, so it is the cleanest fix for "nothing told the user".
   - *Against:*
     - Harnesses ignore unknown fields.
     - A visible footer is a proxy addition to the transcript. It would have to stay in the history until compaction (ADR 0006) or it breaks the append-only prefix (ADR 0002).
     - It does nothing for the model's own confidence.
3. **Tell the model its budget up front.** This is the hosted approach: Anthropic renders the budget and task-budget countdown into the prompt, and Qwen3.8 renders `reasoning_effort`.
   - The cheapest version: send `reasoning_effort: "low"` for the low level and `"medium"` for medium, so the template stops injecting the **xhigh** "validate key assumptions, consider plausible alternatives" text it renders today because the effort is never forwarded *(derived; verify with `/apply-template`)*.
   - *For:* this is the one control Qwen3.8 is officially built around, and it aligns how thorough the model tries to be with the budget it gets.
   - *Against:*
     - The effort text sits in the system message. A level change mid-conversation forces a full re-prefill, which is why ADR 0002 consumes the field. It is fine if the level is fixed per conversation, as profile defaults are.
     - `medium` injects nothing, so a medium run would at least lose the misleading xhigh push.
     - Numeric budgets ("you have ~4000 thinking tokens") aren't something Qwen3.8 was trained on. L1 shows that needs training, so treat it as a hint only.
4. **A short "answer + caveat" instruction in the system prompt.** Example: "If your thinking ends with 'Considering the limited time…', lead your answer with one sentence naming what you didn't verify."
   - *For:* it ties the caveat to a marker the model can see, and costs one stable system-prompt line.
   - *Against:* it is a permanent system-prompt change (one re-prefill, then cached). It depends on the model noticing its own forced marker. It carries the same over- or under-hedging risk as option 1. The two can be combined.
5. **Let the cut land softly, or let thinking continue briefly.**
   - Today llama.cpp cuts at exactly N tokens, mid-word, as with "Option". Nemotron's recipe waits for the next newline (up to +500 tokens); SGLang's processor forces a newline first.
   - The governor could send a larger `reasoning_budget_tokens` (budget + grace) and, while streaming, call `reasoning_end` at the first newline or sentence end after the real budget. The control path forces the same message ([server-context.cpp L3089-L3098](https://github.com/ggml-org/llama.cpp/blob/b12835/tools/server/server-context.cpp#L3089-L3098)).
   - *For:* the model finishes its current thought, so it doesn't answer from half a sentence.
   - *Against:*
     - The budget becomes soft, overshooting by up to the grace.
     - It only works on streamed requests, since control needs the stream (`governor.py` L140-L143). Non-streamed requests would need the plain budget.
     - It doesn't fix an unfinished *analysis*, only an unfinished sentence.
6. **Escalate or retry instead of answering.** When the budget cuts thinking on a hard problem, re-run at the next level up, or continue thinking in a second pass (ADR 0008 already continues an empty answer after its thinking).
   - *For:* this is the hosted posture: don't fake an answer.
   - *Against:* latency and cost roughly double on exactly the hard cases, which is what the levels exist to bound.
7. **Revisit the budgets.** Qwen recommends budgets "above 1024", and the 3.8 card assumes up to 262,144 reasoning tokens. Medium at 4096 cuts many real analyses. Raising it is a trade-off against latency, not a fix for honesty.

**Suggested first steps** (cheap, measurable):
- Do (2), a flag in the final chunk plus a log metric.
- Do (3), forward a fixed effort so the xhigh text stops contradicting low and medium budgets.
- Then A/B (1) and (4) on the recall or runtime eval, counting caveats and contradictions in answers produced after a cut.

---

## Verification to do

1. `/apply-template` with a thinking request as the governor sends it. Confirm the system message contains the **xhigh** "Reasoning effort is set to xhigh…" text (Q1).
2. Send a budget-cut request and confirm `finish_reason` is `"stop"` and that no budget field appears in the response or `timings` (Q7, Q8).
3. On a cut, check where the nudge lands: the last `reasoning_content` delta, followed by `\n</think>` (#28869). Check whether the answer's first sentence ever mentions the cut.
4. A/B nudge wordings and a caveat instruction on a fixed prompt set with cuts forced at 1024 and 4096. Measure accuracy, caveat rate and self-contradiction.
5. Check whether Alibaba Model Studio's `thinking_budget` injects Qwen's phrase: compare `reasoning_content` endings at a tiny budget (Q1, **unverified**).
