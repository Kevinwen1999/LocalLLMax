"""Loading the single LocalLLMax config file."""

from __future__ import annotations

import ipaddress
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

# Qwen3.8 model card, thinking mode. `min_p` is explicit because llama.cpp defaults it to 0.05.
QWEN_THINKING_SAMPLING: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
}

# Profile kinds implemented so far; "managed" arrives with its own ticket.
ProfileKind = Literal["passthrough"]


@dataclass(frozen=True)
class ProxySettings:
    host: str
    port: int


@dataclass(frozen=True)
class Upstream:
    """A llama-server instance the proxy forwards to."""

    name: str
    url: str


@dataclass(frozen=True)
class Profile:
    """A named set of behaviours, selected by the harness through the model name."""

    name: str
    kind: ProfileKind
    upstream: Upstream
    upstream_model: str
    sampling: dict[str, float | int]


@dataclass(frozen=True)
class Config:
    proxy: ProxySettings
    upstreams: dict[str, Upstream]
    profiles: dict[str, Profile]


def load_config(path: Path) -> Config:
    with path.open("rb") as f:
        raw = tomllib.load(f)
    return _parse(raw)


def _parse(raw: dict[str, Any]) -> Config:
    proxy = raw.get("proxy", {})
    host = proxy.get("host", "127.0.0.1")
    if not _is_loopback(host):
        raise ValueError(f"proxy.host {host!r} is not a loopback address; LocalLLMax listens on localhost only")

    upstreams = {name: Upstream(name=name, url=u["url"]) for name, u in raw.get("upstream", {}).items()}
    profiles = {name: _parse_profile(name, p, upstreams) for name, p in raw.get("profiles", {}).items()}
    return Config(
        proxy=ProxySettings(host=host, port=int(proxy.get("port", 4000))),
        upstreams=upstreams,
        profiles=profiles,
    )


def _parse_profile(name: str, raw: dict[str, Any], upstreams: dict[str, Upstream]) -> Profile:
    kind = raw["kind"]
    if kind not in get_args(ProfileKind):
        raise ValueError(
            f"profile {name!r} has kind {kind!r}; supported kinds: {', '.join(get_args(ProfileKind))}"
        )
    upstream = upstreams.get(raw["upstream"])
    if upstream is None:
        raise ValueError(f"profile {name!r} names unknown upstream {raw['upstream']!r}")
    return Profile(
        name=name,
        kind=kind,
        upstream=upstream,
        upstream_model=raw["upstream_model"],
        sampling={**QWEN_THINKING_SAMPLING, **raw.get("sampling", {})},
    )


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
