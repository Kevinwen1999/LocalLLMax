"""Running an eval at a past commit, checked on a scratch repository: the worktree must run that
commit's code and its removal must leave the main checkout's data alone."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from evals.at_commit import checked_out, code_env


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=eval", "-c", "user.email=eval@example.com", *args],
        capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


def commit_version(repo: Path, version: str) -> str:
    """Commit a `localllmax` package whose VERSION is `version`; returns the commit."""
    package = repo / "src" / "localllmax"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(f"VERSION = {version!r}\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", version)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture(autouse=True)
def outside_any_git_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-commit hook runs these tests with GIT_DIR and GIT_INDEX_FILE set to the real
    # repository's; the scratch repository's git commands must not inherit them.
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "checkout"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    longmemeval = repo / "data" / "longmemeval"
    longmemeval.mkdir(parents=True)
    (longmemeval / "longmemeval_s_cleaned.json").write_text("[]", encoding="utf-8")
    return repo


def test_the_worktree_holds_the_code_of_the_commit_asked_for(repo: Path) -> None:
    old = commit_version(repo, "old")
    commit_version(repo, "new")

    with checked_out(repo, old) as worktree:
        assert git(worktree, "rev-parse", "HEAD") == old
        assert "old" in (worktree / "src" / "localllmax" / "__init__.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("started_in", ["worktree", "repo"])  # the eval starts in one, `up` in the other
def test_a_process_with_the_worktree_code_env_imports_its_code_not_the_installed_checkout(
    repo: Path, started_in: str
) -> None:
    # The editable install points `localllmax` at the main checkout; the worktree's must win.
    old = commit_version(repo, "old")
    commit_version(repo, "new")

    with checked_out(repo, old) as worktree:
        version = subprocess.run(
            [sys.executable, "-c", "import localllmax; print(localllmax.VERSION)"],
            cwd=worktree if started_in == "worktree" else repo, env=code_env(worktree),
            capture_output=True, text=True, check=True,
        )
    assert version.stdout.strip() == "old"


def test_the_worktree_sees_the_longmemeval_data_and_its_removal_leaves_the_data_in_place(repo: Path) -> None:
    old = commit_version(repo, "old")

    with checked_out(repo, old) as worktree:
        assert (worktree / "data" / "longmemeval" / "longmemeval_s_cleaned.json").read_text(encoding="utf-8") == "[]"

    assert not worktree.exists()
    assert (repo / "data" / "longmemeval" / "longmemeval_s_cleaned.json").read_text(encoding="utf-8") == "[]"
    assert git(repo, "worktree", "list").count("\n") == 0  # only the main checkout is left
