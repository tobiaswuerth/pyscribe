"""No function body is written twice, however its local names are spelled."""

import ast
import copy
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import override

from tools.files import python_files

TWIN_MIN_STATEMENTS = 3
"""Shorter bodies (a return, a delegation) may repeat; longer ones belong in one function."""


class _RenameLocals(ast.NodeTransformer):
    """Give every name a function binds the number of its first appearance, parameters first."""

    def __init__(self, parameters: Sequence[str], local: set[str]) -> None:
        self._local = local
        self._numbers: dict[str, str] = {}
        for name in parameters:
            self._number(name)

    def _number(self, name: str) -> str:
        return self._numbers.setdefault(name, f"<local {len(self._numbers)}>")

    @override
    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self._local:
            node.id = self._number(node.id)
        return node

    @override
    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.arg = self._number(node.arg)
        return node

    @override
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name:
            node.name = self._number(node.name)
        return self.generic_visit(node)

    def _rename_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        node.name = self._number(node.name)
        return self.generic_visit(node)

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._rename_function(node)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._rename_function(node)


def _bound_names(tree: ast.AST) -> set[str]:
    """Names assigned, caught, passed in or defined inside the tree: its local variables."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler | ast.FunctionDef | ast.AsyncFunctionDef) and (
            node.name
        ):
            bound.add(node.name)
    return bound


def _parameters(arguments: ast.arguments) -> list[str]:
    named = [*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs]
    return [a.arg for a in [*named, arguments.kwarg] if a is not None]


def _body_shape(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Dump the body without its docstring and with local names numbered, so copies match."""
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]  # the docstring
    module = copy.deepcopy(ast.Module(body=body, type_ignores=[]))
    parameters = _parameters(function.args)
    renamed = _RenameLocals(parameters, _bound_names(module) | set(parameters)).visit(module)
    return ast.dump(renamed, annotate_fields=False)


def twin_functions(sources: Mapping[str, str]) -> list[str]:
    seen: defaultdict[str, list[str]] = defaultdict(list)
    for name, source in sorted(sources.items()):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                statements = sum(isinstance(n, ast.stmt) for n in ast.walk(node)) - 1
                if statements >= TWIN_MIN_STATEMENTS:
                    seen[_body_shape(node)].append(f"{name}:{node.lineno} {node.name}")
    return [
        "Same body written twice; keep one function and call it: " + ", ".join(places)
        for places in seen.values()
        if len(places) > 1
    ]


def twins(root: Path) -> list[str]:
    sources = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in python_files(root)
        if p.suffix == ".py"
    }
    return twin_functions(sources)
