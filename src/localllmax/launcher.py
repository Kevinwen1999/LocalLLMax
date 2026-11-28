"""The startup command: bring up every configured llama-server, each pinned to its GPU, then the proxy."""

from __future__ import annotations

import ctypes
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from localllmax.config import Config, EngineSettings, LaunchSettings

log = logging.getLogger("localllmax.launcher")

READY_TIMEOUT_S = 600.0
# More layers than any model has: offload the whole model to the GPU.
ALL_LAYERS = "999"
# Tokens drafted per step from the MTP head (llama.cpp's default).
MTP_DRAFT_TOKENS = "3"


@dataclass(frozen=True)
class ServerAddress:
    host: str
    port: int

    @classmethod
    def from_url(cls, name: str, url: str) -> ServerAddress:
        parsed = urlparse(url)
        if parsed.port is None:
            raise RuntimeError(f"upstream {name!r} url {url!r} needs an explicit port to launch a server on")
        return cls(parsed.hostname or "127.0.0.1", parsed.port)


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


def server_command(engine: EngineSettings, alias: str, address: ServerAddress, launch: LaunchSettings) -> list[str]:
    cmd = [
        str(engine.llama_server),
        "--model", str(launch.model),
        "--alias", alias,
        "--host", address.host,
        "--port", str(address.port),
        "--n-gpu-layers", ALL_LAYERS,
        "--ctx-size", str(launch.ctx_size),
        "--parallel", str(launch.parallel),
        "--cache-type-k", launch.cache_type_k,
        "--cache-type-v", launch.cache_type_v,
        "--flash-attn", launch.flash_attn,
        "--no-mmproj",
        "--no-ui",
    ]
    if launch.cache_ram_mib is not None:
        cmd += ["--cache-ram", str(launch.cache_ram_mib)]
    if launch.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", MTP_DRAFT_TOKENS]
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


def ensure_port_free(name: str, address: ServerAddress) -> None:
    """Refuse to start when something already listens there; a leftover llama-server would
    otherwise answer the health check while the new one dies on the bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        if s.connect_ex((address.host, address.port)) == 0:
            raise RuntimeError(
                f"{name}: port {address.port} is already in use (a leftover llama-server or LM Studio's server?). "
                "Stop it and run `up` again."
            )


def wait_ready(name: str, url: str, proc: subprocess.Popen[bytes], log_file: Path) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited with code {proc.returncode}; see {log_file}")
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{name} not ready after {READY_TIMEOUT_S:.0f}s; see {log_file}")


class _KillOnCloseJob:
    """A Windows Job Object that kills every process in it when the launcher exits, however
    it exits (Ctrl+C, a crash, or Task Manager), so no llama-server is left holding VRAM."""

    _EXTENDED_LIMIT_INFORMATION = 9
    _KILL_ON_JOB_CLOSE = 0x2000

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class _ExtendedLimits(ctypes.Structure):
        pass

    _ExtendedLimits._fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]

    def __init__(self) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        handle = kernel32.CreateJobObjectW(None, None)
        limits = self._ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = self._KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            ctypes.c_void_p(handle), self._EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
        )
        if not handle or not ok:
            log.warning("could not create a kill-on-close job; servers may outlive a hard-killed launcher")
            return
        self._handle = handle

    def add(self, proc: subprocess.Popen[bytes]) -> None:
        if self._handle is None:
            return
        process_handle = int(proc._handle)  # type: ignore[attr-defined]
        if not ctypes.windll.kernel32.AssignProcessToJobObject(
            ctypes.c_void_p(self._handle), ctypes.c_void_p(process_handle)
        ):
            log.warning("could not tie pid %d to the launcher; it may outlive a hard kill", proc.pid)


def _watch(procs: dict[str, subprocess.Popen[bytes]], log_dir: Path, stop: threading.Event) -> None:
    """Report any server that dies after startup, so the proxy isn't silently left without it."""
    reported: set[str] = set()
    while not stop.wait(5):
        for name, proc in procs.items():
            if name not in reported and proc.poll() is not None:
                reported.add(name)
                log.error("%s exited with code %s; see %s", name, proc.returncode, log_dir / f"{name}.log")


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
    job = _KillOnCloseJob()
    procs: dict[str, subprocess.Popen[bytes]] = {}
    stop_watching = threading.Event()
    try:
        for upstream in config.upstreams.values():
            launch = upstream.launch
            if launch is None:
                continue
            address = ServerAddress.from_url(upstream.name, upstream.url)
            ensure_port_free(upstream.name, address)
            uuid = find_gpu(launch.gpu, uuids)
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid}
            log_file = engine.log_dir / f"{upstream.name}.log"
            cmd = server_command(engine, launch.alias or upstream.name, address, launch)
            log.info("starting %s on %s: %s", upstream.name, launch.gpu, " ".join(cmd))
            with log_file.open("wb") as out:
                proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
            job.add(proc)
            procs[upstream.name] = proc
            started = time.monotonic()
            wait_ready(upstream.name, upstream.url, proc, log_file)
            log.info("%s ready at %s after %.0fs", upstream.name, upstream.url, time.monotonic() - started)
        threading.Thread(target=_watch, args=(procs, engine.log_dir, stop_watching), daemon=True).start()
        yield
    finally:
        stop_watching.set()
        for proc in procs.values():
            proc.terminate()
        for proc in procs.values():
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
