"""Loading the single LocalLLMax config file."""

from __future__ import annotations

import ipaddress
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

# Qwen3.8 model card sampler settings, one set for thinking on and one for thinking level
# "off". `min_p` is explicit because llama.cpp defaults it to 0.05.
QWEN_THINKING_SAMPLING: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
}
QWEN_NON_THINKING_SAMPLING: dict[str, float | int] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
}

# Thinking levels and their reasoning budgets in tokens. A budget of 0 turns thinking off.
DEFAULT_THINKING_LEVELS: dict[str, int] = {"off": 0, "low": 1024, "medium": 4096, "high": 12288}
DEFAULT_THINKING_LEVEL = "medium"
# The nudge Qwen documents for ending thinking early.
DEFAULT_BUDGET_MESSAGE = (
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
)


@dataclass(frozen=True)
class LoopDetectorSettings:
    """A loop is the latest `run_chars` of reasoning appearing `repeats` times within the
    last `window_chars`. Characters stand in for tokens (about 4 per token), because the
    stream carries text, not token ids: 120 characters is roughly a 30-token run."""

    run_chars: int = 120
    repeats: int = 3
    window_chars: int = 4000


@dataclass(frozen=True)
class ThinkingSettings:
    """Thinking levels and the thinking governor's settings, shared by all profiles."""

    levels: dict[str, int]
    budget_message: str
    loop_detector: LoopDetectorSettings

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
    # Sampler values that replace the Qwen defaults for this profile.
    sampling_overrides: dict[str, float | int]
    # The thinking level used when the harness doesn't ask for one.
    default_thinking_level: str


@dataclass(frozen=True)
class Config:
    proxy: ProxySettings
    upstreams: dict[str, Upstream]
    profiles: dict[str, Profile]
    thinking: ThinkingSettings


def load_config(path: Path) -> Config:
    with path.open("rb") as f:
        raw = tomllib.load(f)
    return _parse(raw)


def _parse(raw: dict[str, Any]) -> Config:
    proxy = raw.get("proxy", {})
    host = proxy.get("host", "127.0.0.1")
    if not _is_loopback(host):
        raise ValueError(f"proxy.host {host!r} is not a loopback address; LocalLLMax listens on localhost only")

    thinking = _parse_thinking(raw.get("thinking", {}))
    upstreams = {name: Upstream(name=name, url=u["url"]) for name, u in raw.get("upstream", {}).items()}
    profiles = {
        name: _parse_profile(name, p, upstreams, thinking) for name, p in raw.get("profiles", {}).items()
    }
    return Config(
        proxy=ProxySettings(host=host, port=int(proxy.get("port", 4000))),
        upstreams=upstreams,
        profiles=profiles,
        thinking=thinking,
    )


def _parse_thinking(raw: dict[str, Any]) -> ThinkingSettings:
    return ThinkingSettings(
        levels={**DEFAULT_THINKING_LEVELS, **raw.get("levels", {})},
        budget_message=raw.get("budget_message", DEFAULT_BUDGET_MESSAGE),
        loop_detector=LoopDetectorSettings(**raw.get("loop_detector", {})),
    )


def _parse_profile(
    name: str, raw: dict[str, Any], upstreams: dict[str, Upstream], thinking: ThinkingSettings
) -> Profile:
    kind = raw["kind"]
    if kind not in get_args(ProfileKind):
        raise ValueError(
            f"profile {name!r} has kind {kind!r}; supported kinds: {', '.join(get_args(ProfileKind))}"
        )
    upstream = upstreams.get(raw["upstream"])
    if upstream is None:
        raise ValueError(f"profile {name!r} names unknown upstream {raw['upstream']!r}")
    level = raw.get("default_thinking_level", DEFAULT_THINKING_LEVEL)
    if level not in thinking.levels:
        raise ValueError(
            f"profile {name!r} has thinking level {level!r}; levels: {', '.join(thinking.levels)}"
        )
    return Profile(
        name=name,
        kind=kind,
        upstream=upstream,
        upstream_model=raw["upstream_model"],
        sampling_overrides=dict(raw.get("sampling", {})),
        default_thinking_level=level,
    )


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
