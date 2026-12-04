"""Run a hardware eval at a past commit, such as the commit an earlier run used, so the two compare.

    python -m evals.at_commit <commit> [--config localllmax.toml] recall|runtime|benchmark [eval options]

Start it from this checkout with nothing serving on the config's proxy port; it brings up its own.

1. It checks the commit out into a temporary git worktree. The editable install points
   `localllmax` at this checkout's src/, so `up` and the eval run with PYTHONPATH set to the
   worktree's src/ instead.
2. The config stays this checkout's, passed by absolute path: its relative paths (engine, models,
   store, logs) resolve beside it, so the run uses this checkout's files. LongMemEval's data, which
   the recall eval reads from its working directory, is linked into the worktree.
3. It starts `up` and waits for the proxy, runs the eval, and copies its report into this
   checkout's evals/reports/.
4. Afterwards it stops `up` and the engines under it, unlinks the data, and only then removes the
   worktree, so the removal can't reach the data.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

LONGMEMEVAL_DIR = Path("data/longmemeval")
REPORTS_DIR = Path("evals/reports")
# Loading the models onto the GPUs, cold from disk, is the slow part.
PROXY_START_TIMEOUT_S = 900
UP_LOG = Path("logs/up-at-commit.log")


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def code_env(worktree: Path) -> dict[str, str]:
    """The environment for a process that must run the worktree's code, not the installed checkout's."""
    paths = [str(worktree / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "PYTHONUNBUFFERED": "1"}


@contextmanager
def checked_out(repo: Path, commit: str) -> Iterator[Path]:
    """A temporary worktree of `repo` at `commit`, with the repo's LongMemEval data linked in."""
    scratch = Path(tempfile.mkdtemp(prefix="localllmax-at-"))
    worktree = scratch / "tree"
    try:
        git(repo, "worktree", "add", "--detach", str(worktree), commit)
    except subprocess.CalledProcessError:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    link = worktree / LONGMEMEVAL_DIR
    try:
        if (repo / LONGMEMEVAL_DIR).is_dir():
            link.parent.mkdir(parents=True, exist_ok=True)
            # A junction: unlike a directory symlink, it needs no admin rights or developer mode.
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str((repo / LONGMEMEVAL_DIR).resolve())],
                capture_output=True, check=True,
            )
        yield worktree
    finally:
        if link.exists():
            os.rmdir(link)  # removes the junction itself, never what it points to
        if link.exists():
            raise RuntimeError(f"{link} is still linked to the data; remove it before removing {worktree}")
        git(repo, "worktree", "remove", "--force", str(worktree))
        shutil.rmtree(scratch, ignore_errors=True)


def proxy_url(config: Path) -> str:
    proxy = tomllib.loads(config.read_text(encoding="utf-8"))["proxy"]
    return f"http://{proxy['host']}:{proxy['port']}"


def proxy_answers(url: str) -> bool:
    try:
        return httpx.get(f"{url}/v1/models", timeout=5).is_success
    except httpx.HTTPError:
        return False


@contextmanager
def serving(repo: Path, worktree: Path, config: Path, log: Path) -> Iterator[None]:
    """`up` with the worktree's code, until the block ends; then it and its engines are stopped."""
    url = proxy_url(config)
    if proxy_answers(url):
        raise SystemExit(f"A proxy is already serving {url}: stop it, or the eval would run against its code.")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as out:
        up = subprocess.Popen(
            [sys.executable, "-m", "localllmax", "up", "--config", str(config)],
            # Started from the repo, not the worktree: the engines it launches inherit the working
            # directory and outlive it by a moment, which would hold the worktree open on removal.
            cwd=repo, env=code_env(worktree), stdout=out, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + PROXY_START_TIMEOUT_S
            while not proxy_answers(url):
                if up.poll() is not None or time.monotonic() > deadline:
                    raise SystemExit(f"`up` didn't bring the proxy up at {url}; see {log}.")
                time.sleep(2)
            print(f"proxy up at {url}, running the code of {git(worktree, 'rev-parse', '--short', 'HEAD')}")
            yield
        finally:
            # The whole tree: `up` and the llama-servers it launched.
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(up.pid)], capture_output=True)
            up.wait()


def main() -> None:
    parser = argparse.ArgumentParser(prog="evals.at_commit")
    parser.add_argument("commit", help="the commit whose code runs, such as an earlier run's")
    parser.add_argument("--config", type=Path, default=Path("localllmax.toml"), help="this checkout's config")
    parser.add_argument("eval", choices=["recall", "runtime", "benchmark"])
    parser.add_argument("eval_args", nargs=argparse.REMAINDER, help="passed to the eval as they are")
    args = parser.parse_args()

    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    config = args.config.resolve()
    with checked_out(repo, args.commit) as worktree, serving(repo, worktree, config, repo / UP_LOG):
        status = subprocess.run(
            [sys.executable, "-u", "-m", f"evals.{args.eval}", "--config", str(config), *args.eval_args],
            cwd=worktree, env=code_env(worktree),
        ).returncode
        (repo / REPORTS_DIR).mkdir(parents=True, exist_ok=True)
        for report in (worktree / REPORTS_DIR).glob("*.md"):
            shutil.copy2(report, repo / REPORTS_DIR / report.name)
            print(f"report: {REPORTS_DIR / report.name}")
    sys.exit(status)


if __name__ == "__main__":
    main()
