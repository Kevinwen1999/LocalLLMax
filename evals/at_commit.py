"""Run a hardware eval at a past commit, such as the commit an earlier run used, so the two compare.

    python -m evals.at_commit <commit> [--config localllmax.toml] recall|runtime|benchmark [eval options]

Start it from this checkout with nothing serving on the config's proxy port; it brings up its own.
One run at a time.

1. It removes any worktree an earlier run left behind when stopped too hard for its cleanup to
   run (a shutdown, a killed task), unlinking the data first as in step 5.
2. It checks the commit out into a temporary git worktree. The editable install points
   `localllmax` at this checkout's src/, so `up` and the eval run with PYTHONPATH set to the
   worktree's src/ instead.
3. The config stays this checkout's, passed by absolute path: its relative paths (engine, models,
   store, logs) resolve beside it, so the run uses this checkout's files. LongMemEval's data, which
   the recall eval reads from its working directory, is linked into the worktree.
4. It starts `up`, with its output in a log of the run's own, logs/up-<commit>-<time>.log, and
   waits for the proxy. It runs the eval and copies the report it wrote into this checkout's
   evals/reports/; reports committed at the commit are left alone.
5. Afterwards it stops `up` and the engines under it, unlinks the data, and only then removes the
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
from datetime import datetime
from pathlib import Path

import httpx

LONGMEMEVAL_DIR = Path("data/longmemeval")
# Each run's worktree is <temp>/<SCRATCH_PREFIX>…/<WORKTREE_NAME>: how the next run finds a leftover.
SCRATCH_PREFIX = "localllmax-at-"
WORKTREE_NAME = "tree"
REPORTS_DIR = Path("evals/reports")
# Loading the models onto the GPUs, cold from disk, is the slow part.
PROXY_START_TIMEOUT_S = 900
LOGS_DIR = Path("logs")


def print_now(line: str) -> None:
    """Print a line of this run's own, flushed: when output goes to a file, it would otherwise sit
    in the buffer while the eval's unbuffered lines go past it."""
    print(line, flush=True)


def up_log(commit: str, started: datetime) -> Path:
    """Where a run started at `started` writes `up`'s output: a log of its own, so a write-up can
    cite it after later runs."""
    return LOGS_DIR / f"up-{commit}-{started:%Y%m%d-%H%M%S}.log"


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def code_env(worktree: Path) -> dict[str, str]:
    """The environment for a process that must run the worktree's code, not the installed checkout's."""
    paths = [str(worktree / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "PYTHONUNBUFFERED": "1"}


def check_out(repo: Path, commit: str) -> Path:
    """A temporary worktree of `repo` at `commit`, with the repo's LongMemEval data linked in.
    It stays until `remove_worktree`, or the next run's `remove_leftover_worktrees`."""
    scratch = Path(tempfile.mkdtemp(prefix=SCRATCH_PREFIX))
    worktree = scratch / WORKTREE_NAME
    try:
        git(repo, "worktree", "add", "--detach", str(worktree), commit)
    except subprocess.CalledProcessError:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    try:
        if (repo / LONGMEMEVAL_DIR).is_dir():
            link = worktree / LONGMEMEVAL_DIR
            link.parent.mkdir(parents=True, exist_ok=True)
            # A junction: unlike a directory symlink, it needs no admin rights or developer mode.
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str((repo / LONGMEMEVAL_DIR).resolve())],
                capture_output=True, check=True,
            )
    except BaseException:
        remove_worktree(repo, worktree)
        raise
    return worktree


def remove_worktree(repo: Path, worktree: Path) -> None:
    """Unlink the data, and only then remove the worktree and its scratch folder, so the removal
    can't reach the data. Anything but a junction where the link should be stops it, untouched."""
    link = worktree / LONGMEMEVAL_DIR
    if os.path.lexists(link):
        if not os.path.isjunction(link):
            raise RuntimeError(f"{link} isn't the junction a run makes; remove {worktree} by hand")
        os.rmdir(link)  # removes the junction itself, never what it points to
    git(repo, "worktree", "remove", "--force", str(worktree))
    shutil.rmtree(worktree.parent, ignore_errors=True)


@contextmanager
def checked_out(repo: Path, commit: str) -> Iterator[Path]:
    """`check_out`, removed again when the block ends."""
    worktree = check_out(repo, commit)
    try:
        yield worktree
    finally:
        remove_worktree(repo, worktree)


def remove_leftover_worktrees(repo: Path) -> list[Path]:
    """Remove the worktrees earlier runs left behind, stopped too hard for their `finally` to run;
    one whose folder is already gone is pruned. Returns them. Only one run may go at a time: this
    would remove a running one's worktree too."""
    listing = git(repo, "worktree", "list", "--porcelain")
    worktrees = [Path(line.removeprefix("worktree ")) for line in listing.splitlines() if line.startswith("worktree ")]
    leftovers = [path for path in worktrees
                 if path.name == WORKTREE_NAME and path.parent.name.startswith(SCRATCH_PREFIX)]
    for worktree in leftovers:
        if worktree.exists():
            remove_worktree(repo, worktree)
        else:
            shutil.rmtree(worktree.parent, ignore_errors=True)
    git(repo, "worktree", "prune")
    return leftovers


def reports_in(worktree: Path) -> set[str]:
    """The reports the worktree holds now: before the eval, those committed at the commit."""
    return {report.name for report in (worktree / REPORTS_DIR).glob("*.md")}


def copy_new_reports(repo: Path, worktree: Path, already_there: set[str]) -> list[Path]:
    """Copy into `repo` the reports the eval wrote, leaving out `already_there`: a report
    committed at the commit may have been corrected in `repo` since."""
    (repo / REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    copied = []
    for name in sorted(reports_in(worktree) - already_there):
        shutil.copy2(worktree / REPORTS_DIR / name, repo / REPORTS_DIR / name)
        copied.append(REPORTS_DIR / name)
    return copied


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
    """`up` with the worktree's code, until the block ends; then it and its engines are stopped.
    Nothing may be serving the config's proxy port already (see `main`)."""
    url = proxy_url(config)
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
            print_now(f"proxy up at {url}, running the code of {git(worktree, 'rev-parse', '--short', 'HEAD')}")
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
    url = proxy_url(config)
    if proxy_answers(url):
        # Checked before the cleanup too: the proxy may be another run's, with its worktree in use.
        raise SystemExit(f"A proxy is already serving {url}: stop it, or the eval would run against its code.")
    for leftover in remove_leftover_worktrees(repo):
        print_now(f"cleaned up a worktree an earlier run left behind (removed, or pruned if gone): {leftover}")
    log = up_log(git(repo, "rev-parse", "--short", args.commit), datetime.now())
    print_now(f"up log: {log}")
    try:
        with checked_out(repo, args.commit) as worktree, serving(repo, worktree, config, repo / log):
            already_there = reports_in(worktree)
            status = subprocess.run(
                [sys.executable, "-u", "-m", f"evals.{args.eval}", "--config", str(config), *args.eval_args],
                cwd=worktree, env=code_env(worktree),
            ).returncode
            for report in copy_new_reports(repo, worktree, already_there):
                print_now(f"report: {report}")
    finally:
        print_now(f"up log: {log}")
    sys.exit(status)


if __name__ == "__main__":
    main()
