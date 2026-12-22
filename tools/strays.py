import ast
from collections.abc import Iterator, Mapping
from pathlib import Path

from tools.files import python_files

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DOCUMENTED = (ast.Module, ast.ClassDef, *_FUNCTIONS)
_ASSIGNED = (ast.Assign, ast.AnnAssign, ast.TypeAlias)
_BLOCKS = ("body", "orelse", "finalbody")


def _text(statement: ast.stmt) -> ast.expr | None:
    if not isinstance(statement, ast.Expr):
        return None
    value = statement.value
    plain = isinstance(value, ast.Constant) and isinstance(value.value, str)
    return value if plain or isinstance(value, ast.JoinedStr) else None


def _sets_attributes(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.AnnAssign):
        return isinstance(statement.target, ast.Attribute)
    return isinstance(statement, ast.Assign) and all(
        isinstance(target, ast.Attribute) for target in statement.targets
    )


def _in_place(statements: list[ast.stmt], at: int, *, documented: bool, local: bool) -> bool:
    if isinstance(_text(statements[at]), ast.JoinedStr):
        return False
    if at == 0:
        return documented
    before = statements[at - 1]
    return _sets_attributes(before) if local else isinstance(before, _ASSIGNED)


def _misplaced(node: ast.AST, *, local: bool) -> Iterator[int]:
    documented = isinstance(node, _DOCUMENTED)
    for block in _BLOCKS:
        statements = getattr(node, block, None)
        if not isinstance(statements, list):
            continue
        for at, statement in enumerate(statements):
            if _text(statement) is not None and not _in_place(
                statements, at, documented=documented, local=local
            ):
                yield statement.lineno


def _strays(tree: ast.Module) -> Iterator[int]:
    left: list[tuple[ast.AST, bool]] = [(tree, False)]
    while left:
        node, local = left.pop()
        local = not isinstance(node, ast.ClassDef) and (local or isinstance(node, _FUNCTIONS))
        yield from _misplaced(node, local=local)
        left.extend((child, local) for child in ast.iter_child_nodes(node))


def stray_strings(sources: Mapping[str, str | bytes]) -> list[str]:
    return [
        f"{path}:{line} this string documents nothing: put it under what it describes, or delete it"
        for path, source in sorted(sources.items())
        for line in sorted(_strays(ast.parse(source)))
    ]


def strays(root: Path) -> list[str]:
    sources = {p.relative_to(root).as_posix(): p.read_bytes() for p in python_files(root)}
    return stray_strings({path: text for path, text in sources.items() if path.endswith(".py")})
