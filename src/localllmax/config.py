"""Loading the single LocalLLMax config file."""

from __future__ import annotations

import ipaddress
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProxySettings:
    host: str
    port: int


@dataclass(frozen=True)
class Upstream:
    url: str


# Qwen3.8 model card, thinking mode. `min_p` is explicit because llama.cpp defaults it to 0.05.
QWEN_THINKING_SAMPLING: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
}


@dataclass(frozen=True)
class Profile:
    """A named set of behaviours, selected by the harness through the model name."""

    name: str
    kind: str
    upstream: str
    upstream_model: str
    sampling: dict[str, float | int]


@dataclass(frozen=True)
class Config:
    proxy: ProxySettings
    upstreams: dict[str, Upstream]
    profiles: dict[str, Profile]


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def load_config(path: Path) -> Config:
    with path.open("rb") as f:
        raw = tomllib.load(f)
    return _parse(raw)


def _parse(raw: dict[str, Any]) -> Config:
    proxy = raw.get("proxy", {})
    upstreams = {name: Upstream(url=u["url"]) for name, u in raw.get("upstream", {}).items()}
    profiles = {
        name: Profile(
            name=name,
            kind=p["kind"],
            upstream=p["upstream"],
            upstream_model=p["upstream_model"],
            sampling={**QWEN_THINKING_SAMPLING, **p.get("sampling", {})},
        )
        for name, p in raw.get("profiles", {}).items()
    }
    for profile in profiles.values():
        if profile.upstream not in upstreams:
            raise ValueError(f"profile {profile.name!r} names unknown upstream {profile.upstream!r}")
    host = proxy.get("host", "127.0.0.1")
    if not _is_loopback(host):
        raise ValueError(f"proxy.host {host!r} is not a loopback address; LocalLLMax listens on localhost only")
    return Config(
        proxy=ProxySettings(host=host, port=int(proxy.get("port", 4000))),
        upstreams=upstreams,
        profiles=profiles,
    )
