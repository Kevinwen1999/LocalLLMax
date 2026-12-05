"""Run LocalLLMax.

    python -m localllmax up      start every configured llama-server, then the proxy
    python -m localllmax serve   start only the proxy (the servers are already running)
"""

from __future__ import annotations

import argparse
import contextlib
import logging
from pathlib import Path

import uvicorn

from localllmax.app import create_app
from localllmax.config import load_config
from localllmax.launcher import engines_running

# A line of the proxy log, which the evals read by its words (evals/recall.py, evals/runtime.py).
PROXY_LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


def main() -> None:
    parser = argparse.ArgumentParser(prog="localllmax")
    parser.add_argument("command", nargs="?", choices=["up", "serve"], default="serve")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    args = parser.parse_args()

    config = load_config(args.config)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    # The proxy's own log also goes to a file, so the eval can find governor interventions
    # and token counts by completion id.
    logging.basicConfig(
        level=logging.INFO,
        format=PROXY_LOG_FORMAT,
        handlers=[logging.StreamHandler(), logging.FileHandler(config.log_file("proxy"), encoding="utf-8")],
    )
    servers = engines_running(config) if args.command == "up" else contextlib.nullcontext()
    with servers:
        # Uvicorn logs "Uvicorn running on ..." once the proxy is actually listening.
        uvicorn.run(create_app(config), host=config.proxy.host, port=config.proxy.port)


if __name__ == "__main__":
    main()
