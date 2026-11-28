"""Run LocalLLMax.

    python -m localllmax up      start every configured llama-server, then the proxy
    python -m localllmax serve   start only the proxy (the servers are already running)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from localllmax.app import create_app
from localllmax.config import Config, load_config
from localllmax.launcher import engines_running


def serve(config: Config) -> None:
    uvicorn.run(create_app(config), host=config.proxy.host, port=config.proxy.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="localllmax")
    parser.add_argument("command", nargs="?", choices=["up", "serve"], default="serve")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = load_config(args.config)
    if args.command == "up":
        with engines_running(config):
            logging.getLogger("localllmax").info(
                "proxy at http://%s:%d/v1", config.proxy.host, config.proxy.port
            )
            serve(config)
    else:
        serve(config)


if __name__ == "__main__":
    main()
