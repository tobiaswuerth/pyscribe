"""Joins and waits in the tests end before the test timeout and are checked."""

import ast
import math
import re
from collections.abc import Iterator, Sequence
from typing import cast

import pytest
from fakes import WAIT_S
from repo_files import ROOT, read_pyproject


def _statement_blocks(tree: ast.AST) -> Iterator[list[ast.stmt]]:
    """Yield every non-empty list of statements in the tree: bodies, else and finally blocks."""
    for node in ast.walk(tree):
        for name in ("body", "orelse", "finalbody"):
            block = getattr(node, name, None)
            if isinstance(block, list) and block:
                yield block


def _unchecked_in(block: list[ast.stmt]) -> list[int]:
    lines = []
    for statement, after in zip(block, [*block[1:], None], strict=True):
        match statement:
            case ast.Expr(value=ast.Call(func=ast.Attribute(attr="join") as join) as call) if (
                call.args or call.keywords
            ):
                checked = f"{ast.unparse(join.value)}.is_alive()"
                if after is None or checked not in ast.unparse(after):
                    lines.append(statement.lineno)
    return lines


def _unchecked_joins(source: str) -> list[int]:
    """Lines that join a thread or process with a timeout and do not look whether it ended.

    The statement after the join must use `<what was joined>.is_alive()`.
    """
    blocks = _statement_blocks(ast.parse(source))
    return sorted(line for block in blocks for line in _unchecked_in(block))


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("t.join(5)\n", [1]),
        ("t.join(timeout=5)\nx = 1\n", [1]),
        ("for t in ts:\n    t.join(5)\n", [2]),
        ("t.join(5)\nassert not t.is_alive()\n", []),
        ("t.join(5)\nended = not t.is_alive()\n", []),
        ("t.join(5)\nassert not other.is_alive()\n", [1]),
        ("t.join()\n", []),  # no timeout: it cannot pass silently
        ("text = ', '.join(parts)\n", []),
    ],
)
def test_unchecked_joins_are_found(source: str, flagged: list[int]) -> None:
    assert _unchecked_joins(source) == flagged


def test_every_join_with_a_timeout_in_the_tests_looks_whether_it_ended() -> None:
    """A join that times out returns silently; the test then goes on as if the work had ended."""
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        for line in _unchecked_joins(path.read_text(encoding="utf-8"))
    ]

    assert found == [], (
        "assert not <it>.is_alive() right after these joins, or wrap the threads in "
        f"fakes.threads_end(): {found}"
    )


TEST_TIMEOUT_S = float(read_pyproject()["tool"]["pytest"]["ini_options"]["timeout"])
"""What pytest-timeout gives a test. On Windows it then ends the whole xdist worker, and CI shows
only "worker crashed", without the test's own message."""
_WAITS = {"wait", "join", "wait_idle", "wait_finished", "get", "result", "settimeout"}
_FIRST_IS_TIME = {"wait", "join", "settimeout"}
"""Waits whose first positional is the time (Queue.get and dict.get take other positionals)."""
_WAIT_FUNCTIONS = {"wait_until", "returns_within"}
_WAITS_FOREVER_UNLESS_TIMED = {"wait", "join", "result"}
"""Event.wait, Thread.join and Future.result without a time wait for good (a getter called get
does not, so get is not among them)."""
ENGINE_PROCESS_ONLY = {"engine_targets.py"}
"""Runs only in spawned engine processes, where a long wait stands for work that never ends: the
test process never waits for it."""


def _wait_seconds(call: ast.Call) -> float | None:
    """Return how many seconds a call waits, if it is a wait whose number is written out."""
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else ast.unparse(func)
    if name not in _WAITS | _WAIT_FUNCTIONS:
        return None
    given = [k.value for k in call.keywords if k.arg in {"timeout", "seconds"}]
    if name in _WAITS_FOREVER_UNLESS_TIMED and not given and not call.args:
        return math.inf
    if name in _FIRST_IS_TIME and call.args:
        given.append(call.args[0])
    if name in _WAIT_FUNCTIONS and len(call.args) > 1:  # (what to wait for, how long)
        given.append(call.args[1])
    numbers = [v.value for v in given if isinstance(v, ast.Constant)]
    return next((float(n) for n in numbers if isinstance(n, int | float)), None)


def _marked_timeout(node: ast.AST) -> float | None:
    for decorator in getattr(node, "decorator_list", []):
        match decorator:
            case ast.Call(args=[ast.Constant(value=int() | float() as seconds)]) if (
                ast.unparse(decorator.func) == "pytest.mark.timeout"
            ):
                return float(seconds)
    return None


def _long_waits(source: str, limit: float) -> list[int]:
    """Lines whose wait is as long as the test may run (its own timeout mark, else `limit`)."""
    lines = []
    for top in ast.parse(source).body:
        allowed = _marked_timeout(top) or limit
        lines += [
            node.lineno
            for node in ast.walk(top)
            if isinstance(node, ast.expr)
            and (waits := _waited(node)) is not None
            and waits >= allowed
        ]
        lines += [
            default.lineno
            for node in ast.walk(top)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            for name, default in _defaults(node.args)
            if re.search("timeout|deadline|seconds|wait", name)
            and isinstance(default.value, int | float)
            and default.value >= allowed
        ]
    return sorted(lines)


def _defaults(arguments: ast.arguments) -> list[tuple[str, ast.Constant]]:
    """Pair each parameter that has a written-out default with that default."""
    return [
        (name, value)
        for name, value in _default_expressions(arguments)
        if isinstance(value, ast.Constant)
    ]


def _waited(node: ast.expr) -> float | None:
    """Return the seconds a wait, or a deadline made as `monotonic() + N`, allows if written out."""
    match node:
        case ast.Call():
            return _wait_seconds(node)
        case ast.BinOp(
            op=ast.Add(),
            left=ast.Call(func=clock),
            right=ast.Constant(value=int() | float() as seconds),
        ) if ast.unparse(clock).endswith("monotonic"):
            return float(seconds)
    return None


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("def test():\n    done.wait(30)\n", [2]),
        ("def test():\n    server.settimeout(30)\n", [2]),
        ("def test():\n    manager.wait_idle(timeout=60)\n", [2]),
        ("def test():\n    queue.get(timeout=30)\n", [2]),
        ("def test():\n    wait_until(ready, timeout=45)\n", [2]),
        ("def test():\n    wait_until(ready, 60)\n", [2]),
        ("def test():\n    assert returns_within(stop, 45)\n", [2]),
        ("def poll():\n    end = time.monotonic() + 120\n", [2]),
        ("def poll():\n    end = monotonic() + 29\n", []),
        ("def events(job, deadline_s: float = 60.0):\n    pass\n", [1]),
        ("async def until(ready, deadline_s=30):\n    pass\n", [1]),
        ("def helper(*, timeout=45):\n    pass\n", [1]),
        ("def arrivals(blocks, age_s=40.0):\n    pass\n", []),
        ("def events(job, deadline_s=WAIT_S):\n    pass\n", []),
        ("class Fake:\n    def save(self):\n        self.gate.wait(30)\n", [3]),
        ("def test():\n    done.wait(29)\n", []),
        ("def test():\n    done.wait(WAIT_S)\n", []),
        ("def test():\n    mapping.get(30)\n", []),
        ("@pytest.mark.timeout(60)\ndef test():\n    done.wait(45)\n", []),
        ("class Fake:\n    def read(self):\n        self.gate.wait()\n", [3]),  # forever
        ("def test():\n    worker.join()\n", [2]),
        ("def test():\n    future.result()\n", [2]),
        ("def test():\n    future.result(timeout=WAIT_S)\n", []),
        ("def test():\n    done.wait(timeout=WAIT_S)\n", []),
        ("def test():\n    names = registry.get()\n", []),  # a getter, not a queue
    ],
)
def test_long_waits_are_found(source: str, flagged: list[int]) -> None:
    assert _long_waits(source, limit=30) == flagged


def test_every_wait_in_the_tests_ends_before_the_test_timeout() -> None:
    """Then a hang fails as an assertion that names what was awaited, also on Windows."""
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        if path.name not in ENGINE_PROCESS_ONLY
        for line in _long_waits(path.read_text(encoding="utf-8"), TEST_TIMEOUT_S)
    ]

    assert found == [], f"wait at most fakes.WAIT_S (or mark the test's timeout): {found}"


def test_the_longest_wait_leaves_the_test_time_to_report() -> None:
    assert WAIT_S <= TEST_TIMEOUT_S - 10


def _module_constants(tree: ast.Module) -> dict[str, object]:
    return {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Constant)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }


def _waiting_function(node: ast.stmt) -> ast.FunctionDef | None:
    """Return the function itself, or a class's __init__, whose defaults a call may leave out."""
    if isinstance(node, ast.FunctionDef):
        return node
    if not isinstance(node, ast.ClassDef):
        return None
    init = [n for n in node.body if getattr(n, "name", "") == "__init__"]
    return cast("ast.FunctionDef", init[0]) if init else None


def _long_wait_parameter(
    function: ast.FunctionDef, constants: dict[str, object], limit: float
) -> str | None:
    """Name the last wait parameter of the function that defaults to `limit` s or more."""
    found = None
    for name, default in _default_expressions(function.args):
        seconds = constants.get(default.id) if isinstance(default, ast.Name) else None
        if isinstance(default, ast.Constant):
            seconds = default.value
        if re.search("timeout|deadline|wait", name) and (
            isinstance(seconds, int | float) and seconds >= limit
        ):
            found = name
    return found


def _constants_anywhere(trees: Sequence[ast.Module]) -> dict[str, object]:
    """Map the module constants of all modules by name; where a name repeats, the largest wins."""
    anywhere: dict[str, object] = {}
    for tree in trees:
        for constant, value in _module_constants(tree).items():
            known = anywhere.get(constant)
            if not isinstance(known, int | float) or (
                isinstance(value, int | float) and value > known
            ):
                anywhere[constant] = value
    return anywhere


def _long_default_waits(sources: Sequence[str], limit: float) -> dict[str, str]:
    """Map each function or class whose wait parameter defaults to `limit` s or more to it.

    A call that leaves the parameter out waits that long. Defaults may name a module constant, of
    their own module or one imported from another (where a name repeats, the longest wait counts).
    """
    trees = [ast.parse(source) for source in sources]
    anywhere = _constants_anywhere(trees)
    found: dict[str, str] = {}
    for tree in trees:
        constants = {**anywhere, **_module_constants(tree)}
        for node in tree.body:
            function = _waiting_function(node)
            name = None if function is None else _long_wait_parameter(function, constants, limit)
            if name is not None:
                found[cast("ast.FunctionDef | ast.ClassDef", node).name] = name
    return found


def _default_expressions(arguments: ast.arguments) -> list[tuple[str, ast.expr]]:
    """Pair each parameter that has a default with the expression it defaults to."""
    positional = [*arguments.posonlyargs, *arguments.args][-len(arguments.defaults) or None :]
    pairs = [
        *zip(positional if arguments.defaults else [], arguments.defaults, strict=True),
        *zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True),
    ]
    return [(arg.arg, value) for arg, value in pairs if value is not None]


def _calls_left_to_long_defaults(source: str, long_defaults: dict[str, str]) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = func.attr if isinstance(func, ast.Attribute) else ast.unparse(func)
        wanted = long_defaults.get(called)
        if wanted is not None and wanted not in {k.arg for k in node.keywords}:
            lines.append(node.lineno)
    return sorted(lines)


LIBRARY = (
    "TIMEOUT_S = 600.0\n"
    "class Cli:\n"
    "    def __init__(self, command=None, timeout_s: float = TIMEOUT_S) -> None: ...\n"
    "def output(modules, timeout_s=600.0): ...\n"
    "def quick(timeout_s=5): ...\n"
    "def window(outage_limit_s=120.0): ...\n"
)


IMPORTER = (
    "from library import TIMEOUT_S\n"
    "class Tool:\n"
    "    def __init__(self, timeout_s: float = TIMEOUT_S) -> None: ...\n"
)


def test_waits_that_default_to_longer_than_a_test_may_run_are_found() -> None:
    long_defaults = _long_default_waits([LIBRARY, IMPORTER], limit=30)
    calls = "Cli(FAKE)\nCli(FAKE, timeout_s=WAIT_S)\noutput(m)\nquick()\nlib.output(m)\n"

    assert long_defaults == {"Cli": "timeout_s", "output": "timeout_s", "Tool": "timeout_s"}
    assert _calls_left_to_long_defaults(calls, long_defaults) == [1, 3, 5]


def test_no_test_waits_as_long_as_a_default_made_for_real_use() -> None:
    """Such as the ten minutes Claude may take: a hang should fail the test before its timeout."""
    modules = [*sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "tools").rglob("*.py"))]
    code = [path.read_text(encoding="utf-8") for path in modules]
    long_defaults = _long_default_waits(code, TEST_TIMEOUT_S)
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        for line in _calls_left_to_long_defaults(path.read_text(encoding="utf-8"), long_defaults)
    ]

    assert {"Runner", "stubtest_output"} <= set(long_defaults)
    assert found == [], f"pass a shorter wait, such as fakes.WAIT_S: {found}"
