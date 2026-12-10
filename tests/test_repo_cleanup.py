import ast
from collections.abc import Iterator, Mapping
from itertools import pairwise

import pytest
from repo_files import ROOT

from tools.imports import imported_names

CHECKED = ("src", "tools", "scripts", "hardware", "tests")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _yield_paths(node: ast.AST, path: tuple[ast.AST, ...]) -> Iterator[tuple[ast.AST, ...]]:
    """Each yield of the function, with the nodes that lead from the function down to it."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _SCOPES):
            continue
        if isinstance(child, ast.Yield | ast.YieldFrom):
            yield (*path, child)
        yield from _yield_paths(child, (*path, child))


def _catches_everything(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(name, ast.Name) and name.id == "BaseException" for name in caught)


def _undoes(statements: list[ast.stmt]) -> bool:
    return not all(_does_nothing(s) or isinstance(s, ast.Raise) for s in statements)


def _guarded(parent: ast.AST, child: ast.AST) -> bool:
    # A try around the yield whose finally, or whose handler of every error, does something says
    # what an error undoes.
    return (
        isinstance(parent, ast.Try | ast.TryStar)
        and any(statement is child for statement in parent.body)
        and (
            _undoes(parent.finalbody)
            or any(_catches_everything(h) and _undoes(h.body) for h in parent.handlers)
        )
    )


def _followers(parent: ast.AST, child: ast.AST) -> list[ast.stmt]:
    for _, value in ast.iter_fields(parent):
        if isinstance(value, list) and any(item is child for item in value):
            after = value[[id(item) for item in value].index(id(child)) + 1 :]
            return [statement for statement in after if isinstance(statement, ast.stmt)]
    return []


def _does_nothing(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Return):
        return statement.value is None or isinstance(statement.value, ast.Constant)
    return isinstance(statement, ast.Pass) or (
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
    )


def _skips_cleanup(path: tuple[ast.AST, ...]) -> bool:
    steps = list(pairwise(path))
    if any(_guarded(parent, child) for parent, child in steps):
        return False
    for parent, child in reversed(steps):
        followers = _followers(parent, child)
        if not all(map(_does_nothing, followers)):
            return True
        if any(isinstance(statement, ast.Return | ast.Raise) for statement in followers):
            return False
    return False


def _decorator(node: ast.expr, imported: Mapping[str, str]) -> str:
    head, dot, rest = ast.unparse(node).partition(".")
    return imported.get(head, head) + dot + rest


def cleanup_skipped_on_error(source: str) -> list[str]:
    tree = ast.parse(source)
    imported = imported_names(tree)
    return [
        f"{function.lineno}: {function.name}"
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        and any(_decorator(d, imported).endswith("contextmanager") for d in function.decorator_list)
        and any(map(_skips_cleanup, _yield_paths(function, (function,))))
    ]


def _held(*body: str) -> str:
    return "@contextmanager\ndef held():\n" + "".join(f"    {line}\n" for line in body)


@pytest.mark.parametrize(
    ("source", "found"),
    [
        (_held("take()", "yield", "give()"), ["2: held"]),
        (
            "@contextlib.asynccontextmanager\nasync def held():\n    yield 1\n    await give()\n",
            ["2: held"],
        ),
        (_held("take()", "try:", "    yield", "finally:", "    give()"), []),
        (_held("try:", "    yield", "finally:", "    pass", "give()"), ["2: held"]),
        (_held("try:", "    yield", "except BaseException:", "    raise", "give()"), ["2: held"]),
        (_held("take()", "yield"), []),
        ("def plain():\n    yield 1\n    give()\n", []),
        (_held("with lock:", "    yield", "    give()"), ["2: held"]),
        (_held("if ready:", "    x = yield", "    give(x)"), ["2: held"]),
        (_held("if done:", "    yield", "    return", "yield"), []),
        (_held("with lock:", "    yield", "give()"), ["2: held"]),
        (_held("if ready:", "    yield", "else:", "    yield", "give()"), ["2: held"]),
        (_held("for _ in once:", "    yield", "give()"), ["2: held"]),
        (_held("try:", "    yield", "except OSError:", "    pass", "give()"), ["2: held"]),
        (_held("try:", "    yield", "    give()", "except OSError:", "    pass"), ["2: held"]),
        (_held("try:", "    yield", "    give()", "except* OSError:", "    pass"), ["2: held"]),
        (_held("try:", "    yield", "except* OSError:", "    raise", "finally:", "    give()"), []),
        (_held("yield", "return give()"), ["2: held"]),
        (_held("match mode:", "    case 'a':", "        yield", "        give()"), ["2: held"]),
        (_held("v: int = yield", "give(v)"), ["2: held"]),
        (_held("use((yield))", "give()"), ["2: held"]),
        (_held("yield", "pass"), []),
        (_held("yield", "..."), []),
        (_held("yield", "return None"), []),
        (_held("def later():", "    yield", "    give()", "yield"), []),
        (
            _held(
                "take()",
                "try:",
                "    yield",
                "except (OSError, BaseException):",
                "    drop()",
                "    raise",
                "keep()",
            ),
            [],
        ),
        (
            (
                "from contextlib import contextmanager as cm\n"
                "@cm\ndef held():\n    yield\n    give()\n"
            ),
            ["3: held"],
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
