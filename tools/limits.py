"""Size limits: modules of at most MODULE_LINES lines, classes of at most CLASS_METHODS methods.

The owner sets the limits; a different one needs the owner's approval and its reason here.
"""

import ast
from collections.abc import Mapping
from pathlib import Path

from tools.files import python_files

MODULE_LINES = 400
CLASS_METHODS = 10
"""Every function defined directly in a class body counts: dunder methods, properties and static
methods too. A class nested in another counts its own methods."""


def _oversized_classes(name: str, source: str) -> list[str]:
    return [
        f"{name}:{node.lineno} {node.name} has {methods} methods, more than {CLASS_METHODS}; "
        "split it into classes of one responsibility each."
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ClassDef)
        and (
            methods := sum(isinstance(b, ast.FunctionDef | ast.AsyncFunctionDef) for b in node.body)
        )
        > CLASS_METHODS
    ]


def oversized(sources: Mapping[str, str]) -> list[str]:
    """Name the modules and classes of the sources (path: text) that exceed a limit."""
    problems: list[str] = []
    for name, source in sorted(sources.items()):
        if (lines := len(source.splitlines())) > MODULE_LINES:
            problems.append(
                f"{name} has {lines} lines, more than {MODULE_LINES}; split it into modules of "
                "one responsibility each."
            )
        problems += _oversized_classes(name, source)
    return problems


def limits(root: Path) -> list[str]:
    return oversized(
        {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in python_files(root)}
    )
