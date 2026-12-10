"""A whole inner pytest session may take longer than one event: nothing else may wait as long."""

import ast

import pytest
from repo_files import ROOT


def _session_guards_elsewhere(source: str) -> list[int]:
    tree = ast.parse(source)
    inner_runs = {
        id(keyword.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in {"pytester.runpytest_subprocess", "pytester.run"}
        for keyword in node.keywords
        if keyword.arg == "timeout"
    }
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == "SESSION_WAIT_S"
        and isinstance(node.ctx, ast.Load)
        and id(node) not in inner_runs
    )


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("pytester.runpytest_subprocess('-n', '2', timeout=SESSION_WAIT_S)\n", []),
        ("pytester.run(sys.executable, 'run.py', timeout=SESSION_WAIT_S)\n", []),
        ("from hang_guards import SESSION_WAIT_S\n", []),
        ("done.wait(SESSION_WAIT_S)\n", [1]),
        ("worker.join(timeout=SESSION_WAIT_S)\n", [1]),
        ("limit = SESSION_WAIT_S\n", [1]),
        ("pytester.run(sys.executable, 'x.py', stdin=SESSION_WAIT_S)\n", [1]),
    ],
)
def test_the_longer_guard_of_an_inner_session_is_found_anywhere_else(
    source: str, flagged: list[int]
) -> None:
    assert _session_guards_elsewhere(source) == flagged


def test_only_inner_pytest_sessions_wait_as_long_as_a_session() -> None:
    """A session starts several Python processes, which a busy machine slows several-fold."""
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        for line in _session_guards_elsewhere(path.read_text(encoding="utf-8"))
    ]

    assert found == [], f"wait at most hang_guards.WAIT_S here: {found}"
