"""Run the proxy: `python -m localllmax [--config localllmax.toml]`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from localllmax.app import create_app
from localllmax.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="localllmax")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = load_config(args.config)
    uvicorn.run(create_app(config), host=config.proxy.host, port=config.proxy.port)


if __name__ == "__main__":
    main()
