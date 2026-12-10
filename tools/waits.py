"""The tests have checks of their own (tests/test_repo_waits.py).

Their waits end before the test's time limit, and each join that may time out is checked.
"""

import ast
from collections.abc import Mapping
from pathlib import Path

from tools.files import read_sources

BESIDE_THE_TESTS = ("src", "tools", "scripts", "hardware", "noxfile.py")
WITHOUT_ARGUMENTS = frozenset({"join", "wait", "result", "get", "acquire"})
"""A join or get with an argument is the string or mapping method of that name."""
SUBPROCESS_WAITS = frozenset({"run", "call", "check_call", "check_output"})
_SUBPROCESS_FUNCTIONS = frozenset(f"subprocess.{name}" for name in SUBPROCESS_WAITS)
WAIT_FOR_TIMEOUT_AT = 1
"""Where Condition.wait_for takes its timeout: after the predicate."""


def _blocking(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and node.operand.value != 0
    return isinstance(node, ast.Constant) and (node.value is True or node.value is None)


def _timeout_given(call: ast.Call) -> bool:
    return any(k.arg == "timeout" and not _blocking(k.value) for k in call.keywords)


def _told_to_block(call: ast.Call) -> bool:
    return all(_blocking(argument) for argument in call.args) and all(
        k.arg in {"block", "blocking", "timeout"} and _blocking(k.value) for k in call.keywords
    )


def _unbounded(call: ast.Call, imported: Mapping[str, str]) -> bool:
    function = call.func
    if _timeout_given(call):
        return False
    if isinstance(function, ast.Name):
        return imported.get(function.id) in _SUBPROCESS_FUNCTIONS
    return isinstance(function, ast.Attribute) and _unbounded_method(call, function, imported)


def _unbounded_method(call: ast.Call, method: ast.Attribute, imported: Mapping[str, str]) -> bool:
    if method.attr in WITHOUT_ARGUMENTS:
        return _told_to_block(call)
    if method.attr == "wait_for":
        timeout = call.args[WAIT_FOR_TIMEOUT_AT:]
        return not timeout or _blocking(timeout[0])
    owner = imported.get(ast.unparse(method.value))
    return method.attr == "communicate" or (
        method.attr in SUBPROCESS_WAITS and owner == "subprocess"
    )


def _imported(tree: ast.AST) -> dict[str, str]:
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.asname or alias.name: alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
    return names


def _unbounded_calls(source: str) -> list[ast.Call]:
    tree = ast.parse(source)
    imported = _imported(tree)
    calls = (n for n in ast.walk(tree) if isinstance(n, ast.Call) and _unbounded(n, imported))
    return sorted(calls, key=lambda n: n.lineno)


def unbounded_waits(sources: Mapping[str, str]) -> list[str]:
    return [
        f"{name}:{node.lineno} {ast.unparse(node)} waits without a timeout; give it the shortest "
        "one that suits, and handle the wait running out."
        for name, source in sorted(sources.items())
        for node in _unbounded_calls(source)
    ]


def waits(root: Path) -> list[str]:
    return unbounded_waits(read_sources(root, BESIDE_THE_TESTS))
