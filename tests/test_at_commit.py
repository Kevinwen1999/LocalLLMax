"""Running an eval at a past commit, checked on a scratch repository: the worktree must run that
commit's code and its removal must leave the main checkout's data alone."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from evals.at_commit import (
    check_out,
    checked_out,
    code_env,
    copy_new_reports,
    remove_leftover_worktrees,
    reports_in,
    up_log,
)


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


def test_a_line_printed_now_reaches_redirected_output_at_once(tmp_path: Path) -> None:
    # `os._exit` skips the flush at exit: the line is there only if printing it flushed it.
    out = tmp_path / "at_commit.out"
    with out.open("w", encoding="utf-8") as file:
        subprocess.run(
            [sys.executable, "-c", "import os; from evals.at_commit import print_now; print_now('proxy up'); os._exit(0)"],
            stdout=file, check=True,
        )
    assert out.read_text(encoding="utf-8") == "proxy up\n"


def test_each_run_writes_up_s_output_to_a_log_of_its_own() -> None:
    first = up_log("8a708b1", datetime(2026, 12, 4, 13, 41, 23))
    second = up_log("8a708b1", datetime(2026, 12, 4, 14, 30, 2))

    assert first == Path("logs/up-8a708b1-20261204-134123.log")
    assert second != first


def test_only_the_report_the_eval_wrote_is_copied_back_not_one_committed_at_the_commit(repo: Path) -> None:
    reports = repo / "evals" / "reports"
    reports.mkdir(parents=True)
    (reports / "recall-earlier.md").write_text("as committed", encoding="utf-8")
    old = commit_version(repo, "old")
    (reports / "recall-earlier.md").write_text("corrected since", encoding="utf-8")

    with checked_out(repo, old) as worktree:
        already_there = reports_in(worktree)
        (worktree / "evals" / "reports" / "recall-new.md").write_text("this run's", encoding="utf-8")
        copied = copy_new_reports(repo, worktree, already_there)

    assert copied == [Path("evals/reports/recall-new.md")]
    assert (reports / "recall-new.md").read_text(encoding="utf-8") == "this run's"
    assert (reports / "recall-earlier.md").read_text(encoding="utf-8") == "corrected since"


def test_a_worktree_a_killed_run_left_behind_is_removed_by_the_next_run_and_the_data_kept(repo: Path) -> None:
    old = commit_version(repo, "old")
    left = check_out(repo, old)  # a run whose `finally` never ran: the machine shut down
    assert (left / "data" / "longmemeval" / "longmemeval_s_cleaned.json").exists()

    removed = remove_leftover_worktrees(repo)

    assert [path.resolve() for path in removed] == [left.resolve()]
    assert not left.parent.exists()  # the scratch folder too
    assert (repo / "data" / "longmemeval" / "longmemeval_s_cleaned.json").read_text(encoding="utf-8") == "[]"
    assert git(repo, "worktree", "list").count("\n") == 0


def test_a_leftover_worktree_whose_folder_is_already_gone_is_pruned(repo: Path) -> None:
    old = commit_version(repo, "old")
    left = check_out(repo, old)
    os.rmdir(left / "data" / "longmemeval")  # the junction, so the folder's removal can't reach the data
    shutil.rmtree(left.parent)  # deleted by hand, still registered with git

    removed = remove_leftover_worktrees(repo)

    assert [path.resolve() for path in removed] == [left.resolve()]
    assert git(repo, "worktree", "list").count("\n") == 0


def test_a_real_directory_where_the_data_link_should_be_stops_the_cleanup_untouched(repo: Path) -> None:
    old = commit_version(repo, "old")
    left = check_out(repo, old)
    link = left / "data" / "longmemeval"
    os.rmdir(link)  # the junction
    link.mkdir()
    (link / "longmemeval_s_cleaned.json").write_text("not a copy to lose", encoding="utf-8")

    with pytest.raises(RuntimeError, match="isn't the junction"):
        remove_leftover_worktrees(repo)

    assert (link / "longmemeval_s_cleaned.json").read_text(encoding="utf-8") == "not a copy to lose"
    assert git(repo, "worktree", "list").count("\n") == 1  # still registered
    shutil.rmtree(link)  # tidy up what the test made, by hand as the error asks
    remove_leftover_worktrees(repo)
