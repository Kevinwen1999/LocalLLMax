"""GET /health: whether the proxy and every llama-server behind it are ready, in one call."""

from __future__ import annotations

from pathlib import Path

from tests.conftest import MANAGED_CONFIG, make_proxy
from tests.fakes import FakeLlamaServer, RoutingTransport


async def test_health_is_ok_once_every_upstream_is_ready(tmp_path: Path) -> None:
    servers = {"main.fake": FakeLlamaServer(), "worker.fake": FakeLlamaServer()}
    async with make_proxy(tmp_path, RoutingTransport(servers), config=MANAGED_CONFIG) as proxy:
        r = await proxy.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "upstreams": {"main": "ok", "worker": "ok"}}


async def test_health_names_an_upstream_still_loading_its_model(tmp_path: Path) -> None:
    servers = {"main.fake": FakeLlamaServer(health_status=503), "worker.fake": FakeLlamaServer()}
    async with make_proxy(tmp_path, RoutingTransport(servers), config=MANAGED_CONFIG) as proxy:
        r = await proxy.get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "unavailable", "upstreams": {"main": "loading", "worker": "ok"}}


async def test_health_names_an_upstream_that_is_not_running(tmp_path: Path) -> None:
    servers = {"main.fake": FakeLlamaServer()}
    async with make_proxy(tmp_path, RoutingTransport(servers), config=MANAGED_CONFIG) as proxy:
        r = await proxy.get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "unavailable", "upstreams": {"main": "ok", "worker": "unreachable"}}
