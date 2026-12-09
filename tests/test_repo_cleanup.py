import ast

import pytest
from repo_files import ROOT

CHECKED = ("src", "tools", "scripts", "hardware", "tests")


def cleanup_skipped_on_error(source: str) -> list[str]:
    return [
        f"{function.lineno}: {function.name}"
        for function in ast.walk(ast.parse(source))
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        and any(ast.unparse(d).endswith("contextmanager") for d in function.decorator_list)
        and any(
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Yield | ast.YieldFrom)
            and index < len(function.body) - 1
            for index, statement in enumerate(function.body)
        )
    ]


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("@contextmanager\ndef held():\n    take()\n    yield\n    give()\n", ["2: held"]),
        (
            "@contextlib.asynccontextmanager\nasync def held():\n    yield 1\n    await give()\n",
            ["2: held"],
        ),
        (
            (
                "@contextmanager\ndef held():\n    take()\n    try:\n        yield\n    finally:\n"
                "        give()\n"
            ),
            [],
        ),
        ("@contextmanager\ndef held():\n    take()\n    yield\n", []),
        ("def plain():\n    yield 1\n    give()\n", []),
    ],
)
def test_a_cleanup_that_an_error_in_the_body_would_skip_is_found(
    source: str, found: list[str]
) -> None:
    assert cleanup_skipped_on_error(source) == found


def test_every_context_manager_cleans_up_also_when_its_body_fails() -> None:
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for folder in CHECKED
        for path in sorted((ROOT / folder).rglob("*.py"))
        for line in cleanup_skipped_on_error(path.read_text(encoding="utf-8"))
    ]

    assert found == [], (
        "an error raised in the with block skips what follows the yield: put it in a finally, "
        f"or a failing test leaks into the next ones: {found}"
    )
