# Build a thin custom proxy instead of adopting an existing one

No surveyed project does all four: faithful streaming and tool-call passthrough for coding agents, per-harness profiles, a thinking governor, and cache-aware prompt layout for a hybrid SSM model. We build a thin Python proxy (Starlette/FastAPI + httpx, one SQLite file with FTS5 and sqlite-vec), borrowing ideas such as receipts and a word-for-word store from mnemonic-proxy rather than forking it. See `docs/research/existing-solutions-and-stack.md`.

## Considered Options

- **LiteLLM proxy**: re-serializes stream chunks, with a history of dropped reasoning and tool-call deltas; a PyPI supply-chain compromise in March 2026.
- **Letta**: owns the agent loop and uses only the last user message; its old server is retired.
- **mem0 / OpenMemory**: mem0 is now add-only (no automatic update/delete), and OpenMemory was removed from its repo.
- **Forking mnemonic-proxy**: closest fit, but about two months old; we'd inherit its design without the profile, governor or memory model.
