from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from localllmax.app import create_app
from localllmax.config import load_config
from tests.fakes import FakeLlamaServer

BASE_CONFIG = """
[proxy]
host = "127.0.0.1"
port = 4000

[upstream.main]
url = "http://main.fake"

[profiles."qwen3.8-passthrough"]
kind = "passthrough"
upstream = "main"
upstream_model = "qwen3.8-27b"
"""


def make_proxy(
    tmp_path: Path, upstream_transport: httpx.AsyncBaseTransport, *, config: str = BASE_CONFIG
) -> httpx.AsyncClient:
    """An HTTP client for a proxy configured with `config`, forwarding through `upstream_transport`."""
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(config)
    app = create_app(load_config(config_file), upstream_transport=upstream_transport)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test")


@pytest.fixture
def engine() -> FakeLlamaServer:
    return FakeLlamaServer()


@pytest.fixture
async def proxy(tmp_path: Path, engine: FakeLlamaServer) -> AsyncIterator[httpx.AsyncClient]:
    """A proxy backed by the fake engine."""
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app())) as client:
        yield client
