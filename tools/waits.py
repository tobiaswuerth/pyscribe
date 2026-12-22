"""The tests have checks of their own (tests/test_repo_waits.py).

Their waits end before the test's time limit, and each join that may time out is checked.
"""

import ast
from collections.abc import Iterator, Mapping
from pathlib import Path

from tools.files import read_sources
from tools.imports import imported_names

BESIDE_THE_TESTS = ("src", "tools", "scripts", "hardware", "noxfile.py")
WITHOUT_ARGUMENTS = frozenset({"join", "wait", "result", "get", "acquire", "exception", "select"})
"""A join or get with an argument is the string or mapping method of that name."""
SUBPROCESS_WAITS = frozenset(
    {"run", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
)
_SUBPROCESS_FUNCTIONS = frozenset(f"subprocess.{name}" for name in SUBPROCESS_WAITS)
TIMEOUT_AT = {"wait_for": 1, "communicate": 1}
"""Where the method takes its timeout among its positional arguments."""
QUALIFIED_TIMEOUT_AT = {
    "concurrent.futures.wait": 1,
    "concurrent.futures.as_completed": 1,
    "asyncio.wait_for": 1,
    "asyncio.tasks.wait_for": 1,
    "select.select": 3,
}
KEYWORD_ONLY_TIMEOUT = frozenset(
    f"asyncio.{module}{name}" for module in ("", "tasks.") for name in ("wait", "as_completed")
)
WAITS = WITHOUT_ARGUMENTS | TIMEOUT_AT.keys() | SUBPROCESS_WAITS | {"put", "as_completed"}
"""Calls that wait, so that a timeout of None tells them to wait for ever; a notice's does not."""


def _blocking(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and node.operand.value != 0
    return isinstance(node, ast.Constant) and (node.value is True or node.value is None)


def _keyword_blocks(keyword: ast.keyword) -> bool:
    value = keyword.value
    if keyword.arg in {"block", "blocking"}:
        return isinstance(value, ast.Constant) and bool(value.value)
    return False


def _told_to_block(call: ast.Call) -> bool:
    return all(_blocking(argument) for argument in call.args) and all(
        _keyword_blocks(k) for k in call.keywords
    )


def _positional_timeout_blocks(call: ast.Call, at: int) -> bool:
    timeout = call.args[at:]
    return not timeout or _blocking(timeout[0])


def _qualified_name(function: ast.expr, imported: Mapping[str, str]) -> str | None:
    head, _, rest = ast.unparse(function).partition(".")
    module = imported.get(head)
    return None if module is None else f"{module}.{rest}" if rest else module


def _unbounded(call: ast.Call, imported: Mapping[str, str]) -> bool:
    function = call.func
    qualified = _qualified_name(function, imported)
    if qualified and not any(k.arg == "timeout" for k in call.keywords):
        if qualified in KEYWORD_ONLY_TIMEOUT:
            return True
        if qualified in QUALIFIED_TIMEOUT_AT:
            return _positional_timeout_blocks(call, QUALIFIED_TIMEOUT_AT[qualified])
    timeout = next((k.value for k in call.keywords if k.arg == "timeout"), None)
    if timeout is not None:
        called = qualified or ast.unparse(function)
        return called.rsplit(".", 1)[-1] in WAITS and _blocking(timeout)
    if isinstance(function, ast.Name):
        return imported.get(function.id) in _SUBPROCESS_FUNCTIONS
    return isinstance(function, ast.Attribute) and _unbounded_method(call, function, imported)


def _unbounded_method(call: ast.Call, method: ast.Attribute, imported: Mapping[str, str]) -> bool:
    owner = imported.get(ast.unparse(method.value))
    if method.attr in TIMEOUT_AT:
        return _positional_timeout_blocks(call, TIMEOUT_AT[method.attr])
    if method.attr in WITHOUT_ARGUMENTS:
        return _told_to_block(call)
    return method.attr in SUBPROCESS_WAITS and owner == "subprocess"


def _waited_for_at_the_end(node: ast.AST, imported: Mapping[str, str]) -> Iterator[ast.Call]:
    if isinstance(node, ast.With):
        for item in node.items:
            opened = item.context_expr
            if (
                isinstance(opened, ast.Call)
                and _qualified_name(opened.func, imported) == "subprocess.Popen"
            ):
                yield opened


def _unbounded_calls(source: str) -> list[ast.Call]:
    tree = ast.parse(source)
    imported = imported_names(tree)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _unbounded(n, imported)]
    for node in ast.walk(tree):
        calls.extend(_waited_for_at_the_end(node, imported))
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
