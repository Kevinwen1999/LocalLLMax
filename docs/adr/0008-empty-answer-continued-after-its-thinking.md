# An empty answer is continued after its thinking, once

Qwen3.8 sometimes reasons its way to the answer and then ends the turn without writing it: thinking, no text, no tool calls, `finish_reason` stop. The v2 acceptance run (`docs/research/recall-eval-2026-12-02.md`) lost 3 of 18 planted facts this way on the managed profile, although retrieval had put the facts in the prompt. In a managed reply that ends like this, the proxy makes one more round within the same reply: the same request, with the model's message appended as a trailing assistant message holding its thinking and empty text, and `continue_final_message: "content"` with `add_generation_prompt: false`. llama-server renders that message without its end of turn, so the model continues right after its closed thinking and writes the answer there. The thinking, exactly as the retry sent it, and what follows make one assistant message, which renders as the retry's prompt plus what it generated. The transcript and the model's view hold it as an ordinary reply, and nothing is stored as an addition. The prompt stays append-only (ADR 0002): the retry's prompt is the first round's plus the thinking just generated.

## Considered options

- **Generate the reply again from scratch.** The whole thinking is paid for twice, and the second reply may end empty too.
- **A hidden round with a nudge** (the empty message, then a user message asking for the answer), stored as an addition like lookup rounds. It needs no prefill, but the nudge then stays in the model's view until compaction, and the answer follows an instruction the harness never sent.

## Consequences

- Every managed reply runs through the round machinery of ADR 0007, whether or not it is offered the lookup tool. A streamed managed reply's finish and usage are held until its message ends, and its events reach the harness re-encoded instead of byte for byte. Without the lookup tool, tool calls still go out as they arrive.
- The retry shares the reply's output cap and reasoning budget with its lookup rounds. It isn't made once the cap is used up, and a reply that ended on the cap isn't an empty answer.
- One reply gets at most one retry. If the retry is empty too, or the engine refuses it or can't be reached, the harness gets the empty reply as before, and the proxy logs a warning. Every retry is logged with the reply's completion id.
- The continuation mode has to be named. In the pinned build (b12835, `common/chat.cpp`), a trailing assistant message alone gets mode `auto`, and `auto` resumes the *thinking* when the message has thinking and no text. A named mode with the generation prompt still on is refused with a 400 (`tools/server/server-common.cpp`).
- llama-server's whole (non-streamed) reply repeats the prefilled thinking in `reasoning_content`, and its stream doesn't. The proxy takes the thinking from the empty answer either way, never from the retry.
- This was read from the source, not run against the model. The next recall eval needs to confirm that retries yield text: count retries and warnings in the proxy log.
