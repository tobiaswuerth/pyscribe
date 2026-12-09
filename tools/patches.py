import ast
from collections.abc import Iterator
from pathlib import Path

from tools.files import python_files

_PATCHERS = ("setattr", "delattr")
_OWN = ("pyscribe", "tools", "src")
_FAKE = (
    "pass a fake through its interface instead: a constructor or function parameter, or the test "
    "harness."
)


def patches(root: Path) -> list[str]:
    files = python_files(root)
    local = set(_OWN)
    for file in files:
        parts = file.relative_to(root).parts
        if file.suffix == ".py" and parts[0] != "src":
            local |= {*parts[:-1], file.stem}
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
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if _hides(node, called):
            yield (
                f"{path}:{line}: `{ast.unparse(node)}` hides what it patches; call it with its "
                "target written out."
            )
        elif (patched := _patched(node)) and not _library(patched[1], libraries, local):
            yield (
                f"{path}:{line}: {patched[0]} on `{ast.unparse(patched[1])}` patches PyScribe's "
                f"own code; {_FAKE}"
            )


def _hides(node: ast.AST, called: set[int]) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr in _PATCHERS and id(node) not in called
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _PATCHERS
        and (
            any(isinstance(argument, ast.Starred) for argument in node.args)
            or any(keyword.arg is None for keyword in node.keywords)
        )
    )


def _patched(node: ast.AST) -> tuple[str, ast.expr] | None:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    target = _target(node, node.func.attr)
    return None if target is None else (ast.unparse(node.func), target)


def _target(call: ast.Call, method: str) -> ast.expr | None:
    if method in _PATCHERS:
        keywords = (keyword.value for keyword in call.keywords if keyword.arg == "target")
        return call.args[0] if call.args else next(keywords, None)
    match call.args:
        case [modules, ast.Constant(value=str()) as key, *_] if (
            method == "setitem" and ast.unparse(modules) == "sys.modules"
        ):
            return key
        case _:
            return None


def _libraries(tree: ast.AST, local: set[str]) -> set[str]:
    imported: set[str] = set()
    rebound: set[str] = set()
    for node in ast.walk(tree):
        for name, library in _imports(node, local):
            (imported if library else rebound).add(name)
        rebound.update(_bound(node))
    return imported - rebound


def _imports(node: ast.AST, local: set[str]) -> list[tuple[str, bool]]:
    if isinstance(node, ast.Import):
        return [
            (alias.asname or alias.name.split(".")[0], alias.name.split(".")[0] not in local)
            for alias in node.names
        ]
    if isinstance(node, ast.ImportFrom):
        library = (
            node.level == 0 and node.module is not None and node.module.split(".")[0] not in local
        )
        return [(alias.asname or alias.name, library) for alias in node.names]
    return []


def _bound(node: ast.AST) -> list[str]:
    match node:
        case ast.Name(id=name, ctx=ast.Store()) | ast.arg(arg=name):
            return [name]
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            return [name]
        case (
            ast.ExceptHandler(name=str() as name)
            | ast.MatchAs(name=str() as name)
            | ast.MatchStar(name=str() as name)
        ):
            return [name]
        case _:
            return []


def _library(target: ast.expr, libraries: set[str], local: set[str]) -> bool:
    if isinstance(target, ast.Constant) and isinstance(target.value, str):
        return target.value.split(".")[0] not in local
    root = target
    while isinstance(root, ast.Attribute):
        root = root.value
    return isinstance(root, ast.Name) and root.id in libraries
