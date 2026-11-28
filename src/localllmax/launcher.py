"""The startup command: bring up every configured llama-server, each pinned to its GPU, then the proxy."""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx

from localllmax.config import Config, EngineSettings, Upstream

log = logging.getLogger("localllmax.launcher")

READY_TIMEOUT_S = 600.0


def gpu_uuids() -> dict[str, str]:
    """GPU name -> UUID, from nvidia-smi."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    pairs = (line.rsplit(",", 1) for line in out.splitlines() if line.strip())
    return {name.strip(): uuid.strip() for name, uuid in pairs}


def find_gpu(wanted: str, uuids: dict[str, str]) -> str:
    matches = [uuid for name, uuid in uuids.items() if wanted.lower() in name.lower()]
    if len(matches) != 1:
        raise RuntimeError(f"GPU {wanted!r} matches {len(matches)} of: {', '.join(uuids)}")
    return matches[0]


def server_command(engine: EngineSettings, upstream: Upstream) -> list[str]:
    launch = upstream.launch
    assert launch is not None
    url = urlparse(upstream.url)
    cmd = [
        str(engine.llama_server),
        "--model", str(launch.model),
        "--alias", launch.alias or upstream.name,
        "--host", url.hostname or "127.0.0.1",
        "--port", str(url.port),
        "--n-gpu-layers", "999",
        "--ctx-size", str(launch.ctx_size),
        "--parallel", str(launch.parallel),
        "--cache-type-k", launch.cache_type_k,
        "--cache-type-v", launch.cache_type_v,
        "--flash-attn", launch.flash_attn,
        "--no-mmproj",
        "--no-webui",
    ]
    if launch.cache_ram_mib is not None:
        cmd += ["--cache-ram", str(launch.cache_ram_mib)]
    if launch.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    if launch.embeddings:
        cmd += ["--embeddings"]
    return cmd + list(launch.extra_args)


def check_build(engine: EngineSettings) -> None:
    version = subprocess.run([str(engine.llama_server), "--version"], capture_output=True, text=True)
    out = version.stdout + version.stderr
    found = next((line.strip() for line in out.splitlines() if "build" in line), "unknown")
    if engine.build and f"build {engine.build.lstrip('b')}" not in found:
        log.warning("llama-server reports %r but the config pins build %s", found, engine.build)
    else:
        log.info("llama-server %s", found)


def wait_ready(upstream: Upstream, proc: subprocess.Popen[bytes], log_file: Path) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{upstream.name} exited with code {proc.returncode}; see {log_file}")
        try:
            if httpx.get(f"{upstream.url}/health", timeout=2).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{upstream.name} not ready after {READY_TIMEOUT_S:.0f}s; see {log_file}")


@contextmanager
def engines_running(config: Config) -> Iterator[None]:
    """Start every upstream that has launch settings, wait until each is healthy, and stop
    them all on exit."""
    engine = config.engine
    if engine is None:
        raise RuntimeError("the config has no [engine] section, so there is no llama-server to start")
    check_build(engine)
    engine.log_dir.mkdir(parents=True, exist_ok=True)
    uuids = gpu_uuids()
    procs: list[subprocess.Popen[bytes]] = []
    try:
        for upstream in config.upstreams.values():
            if upstream.launch is None:
                continue
            uuid = find_gpu(upstream.launch.gpu, uuids)
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid}
            log_file = engine.log_dir / f"{upstream.name}.log"
            cmd = server_command(engine, upstream)
            log.info("starting %s on %s: %s", upstream.name, upstream.launch.gpu, " ".join(cmd))
            with log_file.open("wb") as out:
                proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
            procs.append(proc)
            started = time.monotonic()
            wait_ready(upstream, proc, log_file)
            log.info("%s ready at %s after %.0fs", upstream.name, upstream.url, time.monotonic() - started)
        yield
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
