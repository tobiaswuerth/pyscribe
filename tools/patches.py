import ast
from collections.abc import Iterator
from pathlib import Path

from tools.files import python_files

_PATCHERS = ("setattr", "delattr")
_OWN = ("pyscribe", "tools")


def patches(root: Path) -> list[str]:
    files = python_files(root)
    local = set(_OWN) | {
        f.stem for f in files if f.suffix == ".py" and "src" not in f.relative_to(root).parts
    }
    return [
        problem
        for path in files
        for problem in _problems(
            path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"), local
        )
    ]


def _problems(path: str, source: str, local: set[str]) -> Iterator[str]:
    tree = ast.parse(source)
    libraries = _libraries(tree, local)
    for node in ast.walk(tree):
        patched = _patched(node)
        if patched is not None and not _library(patched[1], libraries, local):
            yield (
                f"{path}:{getattr(node, 'lineno', 0)}: monkeypatch.{patched[0]} on "
                f"`{ast.unparse(patched[1])}` patches PyScribe's own code; pass a fake through "
                "its interface instead: a constructor or function parameter, or the test harness."
            )


def _patched(node: ast.AST) -> tuple[str, ast.expr] | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _PATCHERS
        and ast.unparse(node.func.value) == "monkeypatch"
    ):
        return None
    keywords = (keyword.value for keyword in node.keywords if keyword.arg == "target")
    target = node.args[0] if node.args else next(keywords, None)
    return None if target is None else (node.func.attr, target)


def _libraries(tree: ast.AST, local: set[str]) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {
                (alias.asname or alias.name).split(".")[0]
                for alias in node.names
                if alias.name.split(".")[0] not in local
            }
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module.split(".")[0] not in local
        ):
            names |= {alias.asname or alias.name for alias in node.names}
    return names


def _library(target: ast.expr, libraries: set[str], local: set[str]) -> bool:
    if isinstance(target, ast.Constant) and isinstance(target.value, str):
        return target.value.split(".")[0] not in local
    if any(isinstance(node, ast.Subscript | ast.Call) for node in ast.walk(target)):
        return False
    root = target
    while isinstance(root, ast.Attribute):
        root = root.value
    return isinstance(root, ast.Name) and root.id in libraries
