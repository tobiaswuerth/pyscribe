import ast
from collections.abc import Iterator, Mapping
from pathlib import Path

from tools.files import python_files

_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_ASSIGNED = (ast.Assign, ast.AnnAssign, ast.TypeAlias)
_BLOCKS = ("body", "orelse", "finalbody")


def _text(statement: ast.stmt) -> ast.expr | None:
    if not isinstance(statement, ast.Expr):
        return None
    value = statement.value
    plain = isinstance(value, ast.Constant) and isinstance(value.value, str)
    return value if plain or isinstance(value, ast.JoinedStr) else None


def _in_place(statements: list[ast.stmt], at: int, *, documented: bool) -> bool:
    if isinstance(_text(statements[at]), ast.JoinedStr):
        return False
    return (at == 0 and documented) or (at > 0 and isinstance(statements[at - 1], _ASSIGNED))


def _strays(tree: ast.Module) -> Iterator[int]:
    for node in ast.walk(tree):
        for block in _BLOCKS:
            statements = getattr(node, block, None)
            if not isinstance(statements, list):
                continue
            documented = isinstance(node, _DOCUMENTED)
            for at, statement in enumerate(statements):
                if _text(statement) is not None and not _in_place(
                    statements, at, documented=documented
                ):
                    yield statement.lineno


def stray_strings(sources: Mapping[str, str | bytes]) -> list[str]:
    return [
        f"{path}:{line} this string documents nothing: put it under what it describes, or delete it"
        for path, source in sorted(sources.items())
        for line in sorted(_strays(ast.parse(source)))
    ]


def strays(root: Path) -> list[str]:
    sources = {p.relative_to(root).as_posix(): p.read_bytes() for p in python_files(root)}
    return stray_strings({path: text for path, text in sources.items() if path.endswith(".py")})
