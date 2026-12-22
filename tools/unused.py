"""Names that nothing reads: of a module, and what a function fills without looking at it.

Vulture counts a name as used when any module reads that name, so a constant left behind in one
module while another module has one of the same name goes unnoticed there. It also takes filling a
list for a use: a test that collects what went wrong and never looks at it goes unnoticed too.
"""

import ast
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath

from tools.files import python_files

READ_BY_PYTEST = frozenset({"pytest_plugins", "collect_ignore", "pytestmark"})
STAR = "*"
ATTRIBUTE = "."
"""Stands for a module reached at run time, which may be any: no module has this name."""
_COLLECTIONS = frozenset({"Counter", "OrderedDict", "defaultdict", "deque", "dict", "list", "set"})
_FILLERS = frozenset({"add", "append", "clear", "extend", "insert", "update"})


def _defined(tree: ast.Module) -> Iterator[tuple[str, int]]:
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                yield target.id, node.lineno


def _package(parts: tuple[str, ...]) -> str:
    return parts[-1] if parts else ""


def _module(path: str) -> str:
    parts = PurePosixPath(path).with_suffix("").parts
    return _package(parts[:-1]) if parts[-1] == "__init__" else parts[-1]


def _imported_from(path: str, node: ast.ImportFrom) -> str:
    if node.module:
        return node.module.rsplit(".", 1)[-1]
    package = PurePosixPath(path).parent.parts
    return _package(package[: len(package) - node.level + 1])


def _aliases(tree: ast.Module) -> dict[str, str]:
    known: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                if alias.asname:
                    known[alias.asname] = alias.name.rsplit(".", 1)[-1]
    return known


def _owner(base: ast.expr, aliases: Mapping[str, str]) -> str:
    if isinstance(base, ast.Name):
        return aliases.get(base.id, base.id)
    if isinstance(base, ast.Attribute):
        return base.attr
    return ATTRIBUTE


def _read_elsewhere(trees: Mapping[str, ast.Module]) -> set[tuple[str, str]]:
    # A module goes by the last part of its name, so a name it shares with another is kept.
    read: set[tuple[str, str]] = set()
    for path, tree in trees.items():
        aliases = _aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = _imported_from(path, node)
                read.update((module, alias.name) for alias in node.names)
            elif isinstance(node, ast.Attribute):
                read.add((_owner(node.value, aliases), node.attr))
    return read


def _annotations(tree: ast.Module) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.arg | ast.AnnAssign):
            yield from _quoted(node.annotation)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield from _quoted(node.returns)


def _quoted(annotation: ast.expr | None) -> Iterator[str]:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            parsed = ast.parse(annotation.value, mode="eval")
        except SyntaxError:
            return
        yield from (node.id for node in ast.walk(parsed) if isinstance(node, ast.Name))


def _exported(tree: ast.Module) -> Iterator[str]:
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.List | ast.Tuple):
            continue
        if any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets):
            for element in node.value.elts:
                if isinstance(element, ast.Constant) and isinstance(element.value, str):
                    yield element.value


def _read_here(tree: ast.Module) -> set[str]:
    loads = (
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    )
    return {*loads, *_annotations(tree), *_exported(tree)}


def _starts_empty(value: ast.expr | None) -> bool:
    match value:
        case ast.List(elts=[]) | ast.Dict(keys=[]):
            return True
        case ast.Call(
            func=ast.Name(id=name) | ast.Subscript(value=ast.Name(id=name)), args=args, keywords=[]
        ):
            return name in _COLLECTIONS and (not args or name == "defaultdict")
        case _:
            return False


def _filled(tree: ast.Module) -> set[int]:
    return {
        id(node.value)
        for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr in _FILLERS)
        or (isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load))
    }


def _read_within(function: ast.AST, filled: set[int]) -> set[str]:
    read = set[str]()
    for node in ast.walk(function):
        if isinstance(node, ast.Global | ast.Nonlocal):
            read.update(node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            read |= set() if id(node) in filled else {node.id}
    return read


def _begun_empty(function: ast.AST) -> set[tuple[int, str]]:
    begun = set[tuple[int, str]]()
    for node in ast.walk(function):
        if isinstance(node, ast.Assign | ast.AnnAssign) and _starts_empty(node.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            begun |= {(node.lineno, t.id) for t in targets if isinstance(t, ast.Name)}
    return begun


def _only_filled(tree: ast.Module) -> set[tuple[int, str]]:
    filled, found = _filled(tree), set[tuple[int, str]]()
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            read = _read_within(function, filled)
            found |= {(line, name) for line, name in _begun_empty(function) if name not in read}
    return found


def unused_names(sources: Mapping[str, str | bytes]) -> list[str]:
    trees = {path: ast.parse(text) for path, text in sorted(sources.items())}
    elsewhere = _read_elsewhere(trees)
    problems: list[str] = []
    for path, tree in trees.items():
        here, module = _read_here(tree), _module(path)
        for name, line in _defined(tree):
            if (
                name == "_"
                or name.startswith("__")
                or name in READ_BY_PYTEST
                or name in here
                or not {(module, name), (module, STAR), (ATTRIBUTE, name)}.isdisjoint(elsewhere)
            ):
                continue
            problems.append(f"{path}:{line} {name} is defined, but nothing reads it: delete it")
        problems += [
            f"{path}:{line} {name} is filled, but nothing reads it: check what it holds or "
            "delete it"
            for line, name in sorted(_only_filled(tree))
        ]
    return problems


def unused(root: Path) -> list[str]:
    sources = {p.relative_to(root).as_posix(): p.read_bytes() for p in python_files(root)}
    return unused_names({path: text for path, text in sources.items() if path.endswith(".py")})
