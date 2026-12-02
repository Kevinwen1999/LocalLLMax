# The proxy answers lookups inside the reply, holding back all tool calls

The lookup tool belongs to the proxy, so the harness must never see its calls. Thinking and text stream to the harness live. Every tool-call delta is held until the model's message ends, because the proxy can't know whether a lookup call will follow a harness call in the same message. If the message calls lookup, the proxy runs the search, adds the call and its result to the model's view, and generates again within the same reply. The harness sees one reply, with usage summed across rounds. If the message calls lookup and also calls a harness tool, the proxy discards the harness calls and the model makes them again after seeing the result. A tool result has to follow the message that called the tool, so a harness call can't be passed on while the lookup is kept hidden.

## Considered options

- **Buffer the whole reply.** Simpler, but time to first token would rise on every reply, not just replies that look things up.
- **Stream harness tool calls live.** If a harness call streamed before a lookup call in the same message, there would be no valid way to answer both.

## Consequences

- Harnesses get tool calls whole when the message ends, never as streamed partial arguments.
- The reasoning budget and the harness's output cap cover the whole reply across rounds. Each round gets only what is left, and the loop detector watches across rounds.
- One reply makes at most 3 lookups. Any further call is answered with "lookup limit reached; answer from what you have". The tool stays in the list, because removing it would change the prompt's stable start.
- The tool is offered from a conversation's first compaction on, when the prompt's start changes anyway.
- A streamed reply's earlier rounds' thinking and text reach the harness as they arrive, each round's set apart from the last by a blank line. The transcript records the reply as the harness heard it, every round's text, so the harness's echo still matches; the lookup rounds' addition keeps the last round's message as the model gave it, and the model's view shows that in its place, so the model sees its own rounds byte for byte.
