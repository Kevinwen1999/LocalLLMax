from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette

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

# A low level of ten tokens: ten words to the fake engine's tokenizer. A budget the output cap
# shrinks may go below the usual floor, so a small cap can leave it all of ten.
LOW_BUDGET_CONFIG = BASE_CONFIG + "\n[thinking]\nmin_budget_tokens = 1\n\n[thinking.levels]\nlow = 10\n"


def managed_profiles(settings: str = "") -> str:
    """The managed profiles (thinking at the default level, and thinking off), each with these
    extra settings, and the worker upstream that writes their summaries."""
    return f"""
[upstream.worker]
url = "http://worker.fake"

[profiles."qwen3.8-managed"]
kind = "managed"
upstream = "main"
upstream_model = "qwen3.8-27b"
{settings}

[profiles."qwen3.8-fast"]
kind = "managed"
upstream = "main"
upstream_model = "qwen3.8-27b"
default_thinking_level = "off"
{settings}
"""


MANAGED_CONFIG = BASE_CONFIG + managed_profiles()

# Compaction sized for the fake engine's word count (tests/compacting.py): the system prompt
# line is 6 tokens, each turn 32 (a 10-word question, then a 10-word answer with 10 words of
# thinking). Four turns pass the trigger; dropping the oldest two brings the prompt under the
# target. Kept last, so a test can add more [managed] settings after it.
COMPACTION_SIZES = """
[managed]
compaction_trigger_tokens = 120
compaction_target_tokens = 80
"""

# Compaction on its own, as v1 had it: retrieval's snippets and the lookup tool would change the
# prompts these tests size.
COMPACTING_CONFIG = BASE_CONFIG + managed_profiles("retrieval = false\nlookup_tool = false") + COMPACTION_SIZES

# Compaction with retrieval, without the lookup tool, which the tests in test_lookup.py add.
RETRIEVAL_CONFIG = BASE_CONFIG + managed_profiles("lookup_tool = false") + COMPACTION_SIZES

# Compaction with retrieval and the lookup tool, the managed profiles' default.
RETRIEVAL_AND_LOOKUP_CONFIG = MANAGED_CONFIG + COMPACTION_SIZES


# The embeddings upstream that embeds transcript messages, to add to a managed config.
EMBEDDINGS_UPSTREAM = """
[upstream.embeddings]
url = "http://embeddings.fake"
"""
EMBEDDING_CONFIG = MANAGED_CONFIG + EMBEDDINGS_UPSTREAM


@contextlib.asynccontextmanager
async def make_proxy(
    tmp_path: Path, upstream_transport: httpx.AsyncBaseTransport, *, config: str | Config = BASE_CONFIG
) -> AsyncIterator[httpx.AsyncClient]:
    """An HTTP client for a proxy configured with `config` (TOML text, or a Config built in the
    test), forwarding through `upstream_transport`. The proxy starts up and shuts down around
    it as `serve` runs it, which httpx's ASGI transport alone doesn't do."""
    async with make_app(tmp_path, upstream_transport, config=config) as app, client_for(app) as client:
        yield client


def client_for(app: Starlette) -> httpx.AsyncClient:
    """An HTTP client for a started app (see make_app)."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test")


@contextlib.asynccontextmanager
async def make_app(
    tmp_path: Path, upstream_transport: httpx.AsyncBaseTransport, *, config: str | Config = BASE_CONFIG
) -> AsyncIterator[Starlette]:
    """The proxy's ASGI app, started up and shut down around the block, for a test that also
    drives it directly, as a harness leaving mid-request needs (see tests/harness.py)."""
    app = create_app(
        config if isinstance(config, Config) else load_test_config(tmp_path, config),
        upstream_transport=upstream_transport,
    )
    async with app.router.lifespan_context(app):
        yield app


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


@pytest.fixture
def embeddings() -> FakeLlamaServer:
    """The fake embeddings server, which embeds transcript messages."""
    return FakeLlamaServer()


def upstreams(
    engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer | None = None
) -> RoutingTransport:
    """The fake main and worker servers, and the embeddings server if given (without it, that
    upstream behaves like one that isn't running)."""
    servers = {"main.fake": engine, "worker.fake": worker}
    return RoutingTransport(servers if embeddings is None else {**servers, "embeddings.fake": embeddings})


@pytest.fixture
async def managed(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> AsyncIterator[httpx.AsyncClient]:
    """A proxy with the managed profiles, backed by the fake main and worker servers."""
    async with make_proxy(tmp_path, upstreams(engine, worker), config=MANAGED_CONFIG) as client:
        yield client


@pytest.fixture
async def embedding_proxy(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer, embeddings: FakeLlamaServer
) -> AsyncIterator[httpx.AsyncClient]:
    """A managed proxy that embeds its transcript messages with the fake embeddings server."""
    async with make_proxy(tmp_path, upstreams(engine, worker, embeddings), config=EMBEDDING_CONFIG) as client:
        yield client


@pytest.fixture
async def compacting(
    tmp_path: Path, engine: FakeLlamaServer, worker: FakeLlamaServer
) -> AsyncIterator[httpx.AsyncClient]:
    """A managed proxy that compacts after a few short turns."""
    async with make_proxy(tmp_path, upstreams(engine, worker), config=COMPACTING_CONFIG) as client:
        yield client
