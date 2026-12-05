"""Checks on the test suite itself, for the standards in CODING_STANDARDS.md a script can tell."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

TESTS = Path(__file__).parent


def test_a_helper_two_test_files_need_lives_in_a_shared_module() -> None:
    defined_in: defaultdict[str, list[str]] = defaultdict(list)
    for test_file in sorted(TESTS.glob("test_*.py")):
        for node in ast.parse(test_file.read_text(encoding="utf-8")).body:
            # A fixture of the same name in several files is pytest's per-file override.
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not node.name.startswith("test_")
                and not any("fixture" in ast.unparse(decorator) for decorator in node.decorator_list)
            ):
                defined_in[node.name].append(test_file.name)

    copied = {name: files for name, files in defined_in.items() if len(files) > 1}
    assert not copied, (
        f"helpers defined in more than one test file: {copied}. Move each into a shared module "
        "(tests/conversations.py, tests/compacting.py, tests/retrieving.py, tests/samples.py or "
        "tests/proxy_logs.py) and import it."
    )
