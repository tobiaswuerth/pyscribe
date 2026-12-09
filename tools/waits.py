"""Every wait outside the tests has a timeout, so none can hang for good.

The tests have checks of their own (tests/test_repo_waits.py): their waits end before the test's
time limit, and each join that may time out is checked.
"""

import ast
from collections.abc import Mapping
from pathlib import Path

from tools.files import read_sources

BESIDE_THE_TESTS = ("src", "tools", "scripts", "hardware", "noxfile.py")
WITHOUT_ARGUMENTS = frozenset({"join", "wait", "result", "get", "acquire"})
"""Blocking calls that wait for good when given nothing (a join or get with an argument is the
string or mapping method of that name)."""
SUBPROCESS_WAITS = frozenset({"run", "call", "check_call", "check_output"})
WAIT_FOR_TIMEOUT_AT = 1
"""Where Condition.wait_for takes its timeout: after the predicate."""


def _unbounded(call: ast.Call) -> bool:
    function = call.func
    if not isinstance(function, ast.Attribute):
        return False
    if "timeout" in {keyword.arg for keyword in call.keywords}:
        return False
    if function.attr in WITHOUT_ARGUMENTS:
        return not call.args and not call.keywords
    if function.attr == "wait_for":
        return len(call.args) <= WAIT_FOR_TIMEOUT_AT
    if function.attr == "communicate":
        return True
    return function.attr in SUBPROCESS_WAITS and ast.unparse(function.value) == "subprocess"


def unbounded_waits(sources: Mapping[str, str]) -> list[str]:
    """Name every call in the sources (path: text) that may wait without a timeout."""
    return [
        f"{name}:{node.lineno} {ast.unparse(node)} waits without a timeout; give it the shortest "
        "one that suits, and handle the wait running out."
        for name, source in sorted(sources.items())
        for node in sorted(
            (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and _unbounded(n)),
            key=lambda n: n.lineno,
        )
    ]


def waits(root: Path) -> list[str]:
    return unbounded_waits(read_sources(root, BESIDE_THE_TESTS))
