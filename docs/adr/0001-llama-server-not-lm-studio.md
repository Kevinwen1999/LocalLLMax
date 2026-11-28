# Run llama-server directly instead of LM Studio

The models were first run in LM Studio, but the proxy depends on features only llama.cpp's `llama-server` exposes: a per-request reasoning budget and a live "end reasoning" control call (the thinking governor relies on both), exact `/tokenize` and `/apply-template`, slot save/restore, the host-RAM prompt cache, DRY sampling, MTP speculative decoding, and pinning each server to one GPU. LM Studio is kept only to download models; the GGUF files are used in place. See `docs/research/llama-cpp-qwen35-runtime-facts.md`.
