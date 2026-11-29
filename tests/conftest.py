from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from localllmax.app import create_app
from localllmax.config import Config, load_config
from tests.fakes import FakeLlamaServer, RoutingTransport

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

# BASE_CONFIG plus the managed profiles (thinking at the default level, and thinking off) and
# the worker upstream that writes their summaries.
MANAGED_CONFIG = (
    BASE_CONFIG
    + """
[upstream.worker]
url = "http://worker.fake"

[profiles."qwen3.8-managed"]
kind = "managed"
upstream = "main"
upstream_model = "qwen3.8-27b"

[profiles."qwen3.8-fast"]
kind = "managed"
upstream = "main"
upstream_model = "qwen3.8-27b"
default_thinking_level = "off"
"""
)

# MANAGED_CONFIG with compaction sized for the fake engine's word count (tests/compacting.py):
# the system prompt line is 6 tokens, each turn 32 (a 10-word question, then a 10-word answer
# with 10 words of thinking). Four turns pass the trigger; dropping the oldest two brings the
# prompt under the target.
COMPACTING_CONFIG = MANAGED_CONFIG + """
[managed]
compaction_trigger_tokens = 120
compaction_target_tokens = 80
"""


def make_proxy(
    tmp_path: Path, upstream_transport: httpx.AsyncBaseTransport, *, config: str | Config = BASE_CONFIG
) -> httpx.AsyncClient:
    """An HTTP client for a proxy configured with `config` (TOML text, or a Config built in the
    test), forwarding through `upstream_transport`."""
    app = create_app(
        config if isinstance(config, Config) else load_test_config(tmp_path, config),
        upstream_transport=upstream_transport,
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test")


def load_test_config(tmp_path: Path, config: str = BASE_CONFIG) -> Config:
    config_file = tmp_path / "localllmax.toml"
    config_file.write_text(config)
    return load_config(config_file)


@pytest.fixture
def engine() -> FakeLlamaServer:
    return FakeLlamaServer()


@pytest.fixture
async def proxy(tmp_path: Path, engine: FakeLlamaServer) -> AsyncIterator[httpx.AsyncClient]:
    """A proxy backed by the fake engine."""
    async with make_proxy(tmp_path, httpx.ASGITransport(app=engine.app())) as client:
        yield client


@pytest.fixture
def worker() -> FakeLlamaServer:
    """The fake worker server, which writes compaction summaries."""
    return FakeLlamaServer()


def upstreams(engine: FakeLlamaServer, worker: FakeLlamaServer) -> RoutingTransport:
    return RoutingTransport({"main.fake": engine, "worker.fake": worker})


@pytest.fixture
async def managed(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> AsyncIterator[httpx.AsyncClient]:
    """A proxy with the managed profiles, backed by the fake main and worker servers."""
    async with make_proxy(tmp_path, upstreams(engine, worker), config=MANAGED_CONFIG) as client:
        yield client


@pytest.fixture
async def compacting(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> AsyncIterator[httpx.AsyncClient]:
    """A managed proxy that compacts after a few short turns."""
    async with make_proxy(tmp_path, upstreams(engine, worker), config=COMPACTING_CONFIG) as client:
        yield client
