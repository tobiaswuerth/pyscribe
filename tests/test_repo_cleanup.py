import ast
from collections.abc import Iterator

import pytest
from repo_files import ROOT

CHECKED = ("src", "tools", "scripts", "hardware", "tests")


def _yields(statement: ast.stmt) -> bool:
    value = statement.value if isinstance(statement, ast.Expr | ast.Assign) else None
    return isinstance(value, ast.Yield | ast.YieldFrom)


def _blocks(statements: list[ast.stmt]) -> Iterator[list[ast.stmt]]:
    """Yield the statement lists a yield may stand in; a try says itself what it cleans up."""
    yield statements
    for statement in statements:
        if isinstance(statement, ast.Try | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        for field in ("body", "orelse"):
            inner = getattr(statement, field, None)
            if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                yield from _blocks(inner)


def _skips_after_a_yield(block: list[ast.stmt]) -> bool:
    return any(
        _yields(statement) and not all(isinstance(rest, ast.Return) for rest in block[index + 1 :])
        for index, statement in enumerate(block)
    )


def cleanup_skipped_on_error(source: str) -> list[str]:
    return [
        f"{function.lineno}: {function.name}"
        for function in ast.walk(ast.parse(source))
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        and any(ast.unparse(d).endswith("contextmanager") for d in function.decorator_list)
        and any(_skips_after_a_yield(block) for block in _blocks(function.body))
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
        (
            "@contextmanager\ndef held():\n    with lock:\n        yield\n        give()\n",
            ["2: held"],
        ),
        (
            "@contextmanager\ndef held():\n    if ready:\n        x = yield\n        give(x)\n",
            ["2: held"],
        ),
        (
            (
                "@contextmanager\ndef held():\n    if done:\n        yield\n        return\n"
                "    yield\n"
            ),
            [],
        ),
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
