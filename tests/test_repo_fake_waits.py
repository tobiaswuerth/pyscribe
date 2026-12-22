import ast

import pytest
from repo_files import ROOT


def _waits_in_fakes(source: str) -> list[int]:
    fakes = (
        inner
        for outer in ast.walk(ast.parse(source))
        if isinstance(outer, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        for inner in ast.walk(outer)
        if inner is not outer and isinstance(inner, ast.FunctionDef | ast.AsyncFunctionDef)
    )
    return sorted(
        {
            node.lineno
            for fake in fakes
            for node in ast.walk(fake)
            if isinstance(node, ast.stmt) and _waits_for_the_test(node)
        }
    )


def _waits_for_the_test(statement: ast.stmt) -> bool:
    match statement:
        case ast.Assert(test=ast.Call(func=ast.Attribute(attr="wait"))):
            return True
        case ast.Expr(
            value=ast.Call(func=ast.Attribute(attr="wait"), args=[ast.Name(id="WAIT_S"), *_])
        ):
            return True
        case _:
            return False


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("class F:\n    def close(self):\n        assert self.done.wait(5)\n", [3]),
        ("class F:\n    async def get(self):\n        assert done.wait(5), 'x'\n", [3]),
        ("class F:\n    def close(self):\n        wait_released(self.done, 'x')\n", []),
        ("def test_a():\n    assert done.wait(5)\n", []),
        ("def test_a():\n    def handler(r):\n        assert done.wait(5)\n", [3]),
        ("def helper():\n    assert started.wait(5)\n", []),
        ("class F:\n    def a(self):\n        def b():\n            assert d.wait(5)\n", [4]),
        ("class F:\n    def close(self):\n        assert self.closed\n", []),
        ("class F:\n    def end(self):\n        self.release.wait(WAIT_S)\n", [3]),
        ("def test_a():\n    def handler(r):\n        slow.wait(WAIT_S)\n", [3]),
        ("def test_a():\n    def run():\n        start.wait(timeout=WAIT_S)\n", []),
        ("class F:\n    def poll(self, timeout):\n        self.release.wait(timeout)\n", []),
    ],
)
def test_waits_of_a_fake_for_the_test_are_found(source: str, flagged: list[int]) -> None:
    assert _waits_in_fakes(source) == flagged


def test_no_fake_waits_for_the_test_outside_the_hang_guards() -> None:
    """The code a fake serves may catch the AssertionError; a wait in vain must fail the test."""
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        for line in _waits_in_fakes(path.read_text(encoding="utf-8"))
    ]

    assert found == [], f"use hang_guards.wait_released: {found}"
