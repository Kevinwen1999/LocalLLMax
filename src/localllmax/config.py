"""Loading the single LocalLLMax config file."""

from __future__ import annotations

import ipaddress
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from localllmax.text import tokens_in_chars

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
# Each thinking level's name in Qwen3.8's chat template, so the model is told its level as well
# as held to it (ADR 0009). A level with no entry is left to the template.
DEFAULT_TEMPLATE_EFFORT: dict[str, str] = {"low": "low", "medium": "medium", "high": "xhigh"}
# The budget message Qwen documents for ending thinking early, reshaped so the next turn stays cached
# (runtime eval, 2026-11-28). The engine tokenizes this message on its own, while the next
# turn re-tokenizes the whole re-rendered history, so its edges must tokenize the same both
# ways: a leading space (Qwen's "\n\n" merges with a newline or space the reasoning was cut
# off at) and no trailing newline (the engine appends "\n</think>" itself, and the template
# re-renders the trimmed reasoning followed by "\n</think>"). Either mismatch makes the next
# turn reprocess the whole previous answer.
DEFAULT_BUDGET_MESSAGE = (
    " Considering the limited time by the user, I have to give the solution based on the thinking directly now."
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
class AnswerRoom:
    """How much of a harness's output cap is kept for the answer. The cap counts thinking too,
    so with thinking on, the reasoning budget shrinks to fit what the answer leaves."""

    # The answer keeps this share of the cap (`answer_room_fraction` in the config), and never
    # fewer than `min_answer_tokens`.
    fraction: float = 0.5
    min_answer_tokens: int = 1024
    # A shrunk budget never goes below this: 256 is the smallest the runtime eval saw end cleanly.
    min_budget_tokens: int = 256

    def budget_within(self, level_budget: int, cap: int) -> int:
        """The level's budget, shrunk so the answer keeps its room within `cap`. Never more
        than the level's budget."""
        room = max(self.min_answer_tokens, int(cap * self.fraction))
        return min(level_budget, max(self.min_budget_tokens, cap - room))


@dataclass(frozen=True)
class ThinkingSettings:
    """Thinking levels and the thinking governor's settings, shared by all profiles."""

    levels: dict[str, int]
    # Each thinking level's name in the model's chat template, for the levels that have one.
    template_effort: dict[str, str]
    budget_message: str
    loop_detector: LoopDetectorSettings
    answer_room: AnswerRoom
    # On a streamed reply, how many tokens past the reasoning budget the proxy waits for a line
    # end to end the thinking at, before the engine cuts it wherever it is. 0: cut at the budget.
    line_end_wait_tokens: int = 200

# Passthrough: the harness's history reaches the model as sent. Managed: the proxy keeps the
# conversation and builds each prompt from its transcript.
ProfileKind = Literal["passthrough", "managed"]

# Relative to the config file, like every other path in it.
DEFAULT_STORE_PATH = Path("data/localllmax.db")

@dataclass(frozen=True)
class ManagedSettings:
    """When managed conversations are compacted, and by which upstream (spec #1: compact past
    about 24K tokens, down to about 16K, well inside the main server's 64K context)."""

    compaction_trigger_tokens: int = 24576
    compaction_target_tokens: int = 16384
    # The upstream (the worker model) that writes the summaries.
    compaction_upstream: str = "worker"
    # How much transcript text the worker folds into the summary in one pass; more takes several
    # passes. 24,000 characters (about 6K tokens) leaves room in the worker's 16K context.
    compaction_fold_chars: int = 24000
    # The most tokens one worker reply may have. A fold rewrites the whole summary, so this
    # leaves room above what a summary within its budget needs.
    worker_max_tokens: int = 4096
    # The summary's size. A small worker ignores the limit in its instructions, so a longer
    # summary is condensed by a second worker pass.
    summary_budget_words: int = 600
    # Core memory past `core_memory_max_facts` is merged by a worker pass down to at most
    # `core_memory_target_facts`.
    core_memory_max_facts: int = 25
    core_memory_target_facts: int = 20
    # The upstream (llama-server with --embeddings) that embeds every transcript message for
    # retrieval. Optional: without it, messages are full-text indexed but not embedded, and
    # retrieval searches by keywords only.
    embedding_upstream: str = "embeddings"
    # Retrieval drops a hit whose embedding's cosine similarity to the query's is below this
    # (a starting point for nomic-embed-text v1.5, to be tuned with the recall eval).
    retrieval_relevance_floor: float = 0.5
    # How long retrieval waits for its query's embedding before searching by keywords only.
    query_embedding_timeout_seconds: float = 0.5
    # The most of the snippets one turn gets, in tokens (estimated from characters): they are
    # added best first until the next won't fit.
    retrieval_allowance_tokens: int = 1000
    # A snippet is its message clipped to this many characters (about 300 tokens), around the
    # part that best matches the query's words.
    snippet_clip_chars: int = 1200
    # A user message shorter than this many characters is searched together with the text of
    # the model's reply before it, so "yes, do that" finds what was being discussed.
    short_query_chars: int = 200
    # The most lookups the model may make in one reply; a further call is answered with a
    # message saying the limit is reached (ADR 0007).
    max_lookups_per_reply: int = 3


@dataclass(frozen=True)
class ProxySettings:
    host: str
    port: int


@dataclass(frozen=True)
class LaunchSettings:
    """How the startup command runs one llama-server instance."""

    # Matched against `nvidia-smi` GPU names, e.g. "RTX 3090"; the server sees only that GPU.
    gpu: str
    # `~` expands to the user's home, so the file can name LM Studio's model folder portably.
    model: Path
    ctx_size: int
    # The model name the server answers to; profiles send it as `upstream_model`.
    alias: str | None = None
    parallel: int = 1
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    flash_attn: str = "auto"
    # Host-RAM prompt cache in MiB (llama-server's default is 8192).
    cache_ram_mib: int | None = None
    # Speculative decoding from the model's built-in multi-token-prediction head.
    mtp: bool = False
    embeddings: bool = False
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Upstream:
    """A llama-server instance the proxy forwards to."""

    name: str
    url: str
    launch: LaunchSettings | None = None


@dataclass(frozen=True)
class EngineSettings:
    """Where the pinned llama-server build lives, for the startup command."""

    llama_server: Path
    # The build the config was written for; the startup command warns on a mismatch.
    build: str | None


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
    # Managed only: once the conversation is compacted, each new user message brings back the
    # out-of-view messages that match it (retrieval).
    retrieval: bool = False
    # Managed only: once the conversation is compacted, the model is offered the lookup tool,
    # which the proxy answers itself (ADR 0007).
    lookup_tool: bool = False


@dataclass(frozen=True)
class Config:
    proxy: ProxySettings
    upstreams: dict[str, Upstream]
    profiles: dict[str, Profile]
    thinking: ThinkingSettings
    engine: EngineSettings | None = None
    # Where the proxy and each llama-server write their logs.
    log_dir: Path = Path("logs")
    # The SQLite file holding managed conversations' transcripts and the global memory.
    store_path: Path = DEFAULT_STORE_PATH
    managed: ManagedSettings = ManagedSettings()

    def log_file(self, name: str) -> Path:
        """The log of the proxy ("proxy") or of one llama-server (its upstream name)."""
        return self.log_dir / f"{name}.log"


def load_config(path: Path) -> Config:
    # utf-8-sig drops the byte-order mark that Windows editors and PowerShell 5.1 often add.
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    return _parse(raw, base_dir=path.parent)


def _parse(raw: dict[str, Any], base_dir: Path) -> Config:
    proxy = raw.get("proxy", {})
    host = proxy.get("host", "127.0.0.1")
    if not _is_loopback(host):
        raise ValueError(f"proxy.host {host!r} is not a loopback address; LocalLLMax listens on localhost only")

    thinking = _parse_thinking(raw.get("thinking", {}))
    upstreams = {
        name: Upstream(name=name, url=u["url"], launch=_parse_launch(u.get("launch"), base_dir))
        for name, u in raw.get("upstream", {}).items()
    }
    profiles = {
        name: _parse_profile(name, p, upstreams, thinking) for name, p in raw.get("profiles", {}).items()
    }
    engine = raw.get("engine")
    return Config(
        proxy=ProxySettings(host=host, port=int(proxy.get("port", 4000))),
        upstreams=upstreams,
        profiles=profiles,
        thinking=thinking,
        engine=EngineSettings(
            llama_server=_resolve(engine["llama_server"], base_dir),
            build=engine.get("build"),
        )
        if engine
        else None,
        log_dir=_resolve((engine or {}).get("log_dir", "logs"), base_dir),
        store_path=_resolve(raw.get("store", {}).get("path", DEFAULT_STORE_PATH), base_dir),
        managed=_parse_managed(raw.get("managed", {}), upstreams, profiles),
    )


def _parse_managed(
    raw: dict[str, Any], upstreams: dict[str, Upstream], profiles: dict[str, Profile]
) -> ManagedSettings:
    managed = ManagedSettings(**raw)
    if managed.compaction_target_tokens >= managed.compaction_trigger_tokens:
        raise ValueError("managed.compaction_target_tokens must be below managed.compaction_trigger_tokens")
    if not -1 <= managed.retrieval_relevance_floor <= 1:
        raise ValueError("managed.retrieval_relevance_floor is a cosine similarity, from -1 to 1")
    if managed.query_embedding_timeout_seconds <= 0:
        raise ValueError("managed.query_embedding_timeout_seconds must be above 0")
    if managed.retrieval_allowance_tokens <= 0:
        raise ValueError("managed.retrieval_allowance_tokens must be above 0")
    if managed.snippet_clip_chars <= 0:
        raise ValueError("managed.snippet_clip_chars must be above 0")
    if (clip_tokens := tokens_in_chars(managed.snippet_clip_chars)) > managed.retrieval_allowance_tokens:
        # The best hit from a long message would never fit, and retrieval would add nothing.
        raise ValueError(
            f"managed.snippet_clip_chars ({managed.snippet_clip_chars}, about {clip_tokens} tokens) must fit in"
            f" managed.retrieval_allowance_tokens ({managed.retrieval_allowance_tokens})"
        )
    if managed.short_query_chars < 0:
        raise ValueError("managed.short_query_chars can't be below 0")
    if managed.max_lookups_per_reply < 0:
        raise ValueError("managed.max_lookups_per_reply can't be below 0")
    if any(p.kind == "managed" for p in profiles.values()) and managed.compaction_upstream not in upstreams:
        raise ValueError(
            f"managed profiles need the compaction upstream {managed.compaction_upstream!r}; "
            f"upstreams: {', '.join(upstreams)}"
        )
    return managed


def _parse_launch(raw: dict[str, Any] | None, base_dir: Path) -> LaunchSettings | None:
    if raw is None:
        return None
    fields = dict(raw)
    fields["model"] = _resolve(fields["model"], base_dir)
    fields["extra_args"] = tuple(fields.get("extra_args", ()))
    return LaunchSettings(**fields)


def _resolve(path: str | Path, base_dir: Path) -> Path:
    """Relative paths in the config are relative to the config file, not the working directory."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else base_dir / p


def _parse_thinking(raw: dict[str, Any]) -> ThinkingSettings:
    levels = {**DEFAULT_THINKING_LEVELS, **raw.get("levels", {})}
    return ThinkingSettings(
        levels=levels,
        template_effort=_parse_template_effort(raw.get("template_effort"), levels),
        # Trailing whitespace always breaks cache reuse on the next turn (see DEFAULT_BUDGET_MESSAGE),
        # so it is dropped. The leading edge is left alone: a single space is what keeps the cache.
        budget_message=raw.get("budget_message", DEFAULT_BUDGET_MESSAGE).rstrip(),
        loop_detector=LoopDetectorSettings(**raw.get("loop_detector", {})),
        answer_room=_parse_answer_room(raw),
        line_end_wait_tokens=_parse_line_end_wait(raw),
    )


def _parse_line_end_wait(raw: dict[str, Any]) -> int:
    value = raw.get("line_end_wait_tokens", ThinkingSettings.line_end_wait_tokens)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"thinking.line_end_wait_tokens must be a whole number of tokens, 0 or more, not {value!r}")
    return value


def _parse_template_effort(raw: dict[str, Any] | None, levels: dict[str, int]) -> dict[str, str]:
    """A configured table replaces the default one whole: it names one template's efforts, so a
    level it leaves out is left to that template rather than given Qwen3.8's name."""
    if raw is None:
        return dict(DEFAULT_TEMPLATE_EFFORT)
    for level, effort in raw.items():
        if level not in levels:
            raise ValueError(
                f"thinking.template_effort names unknown thinking level {level!r}; levels: {', '.join(levels)}"
            )
        if not levels[level]:
            raise ValueError(f"thinking.template_effort: thinking level {level!r} has no thinking to tell the model of")
        if not isinstance(effort, str) or not effort:
            raise ValueError(
                f"thinking.template_effort.{level} must be the template's name for the level, not {effort!r}"
            )
    return dict(raw)


def _parse_answer_room(raw: dict[str, Any]) -> AnswerRoom:
    defaults = AnswerRoom()
    fraction = raw.get("answer_room_fraction", defaults.fraction)
    if isinstance(fraction, bool) or not isinstance(fraction, int | float) or not 0 < fraction < 1:
        raise ValueError(f"thinking.answer_room_fraction must be a number between 0 and 1, not {fraction!r}")
    tokens = {}
    for key in ("min_answer_tokens", "min_budget_tokens"):
        value = raw.get(key, getattr(defaults, key))
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"thinking.{key} must be a positive whole number of tokens, not {value!r}")
        tokens[key] = value
    return AnswerRoom(fraction=float(fraction), **tokens)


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
    retrieval, lookup_tool = (_managed_switch(raw, name, kind, key) for key in ("retrieval", "lookup_tool"))
    return Profile(
        name=name,
        kind=kind,
        upstream=upstream,
        upstream_model=raw["upstream_model"],
        sampling_overrides=dict(raw.get("sampling", {})),
        default_thinking_level=level,
        retrieval=retrieval,
        lookup_tool=lookup_tool,
    )


def _managed_switch(raw: dict[str, Any], name: str, kind: str, key: str) -> bool:
    """A switch only managed profiles have (on unless switched off); a config error on another
    kind of profile."""
    if kind != "managed" and key in raw:
        raise ValueError(
            f"profile {name!r} sets `{key}`, which only managed profiles have: a {kind} profile's "
            "history reaches the model as sent"
        )
    value = raw.get(key, kind == "managed")
    if not isinstance(value, bool):
        raise ValueError(f"profile {name!r} has {key} {value!r}; it must be true or false")
    return value


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
