import ast
import re
from collections.abc import Iterator

import pytest
from hang_guards import WAIT_S
from repo_files import ROOT

HANG_GUARDS = "hang_guards.py"
REAL_TIME = frozenset(
    {
        "time.monotonic",
        "time.monotonic_ns",
        "time.perf_counter",
        "time.perf_counter_ns",
        "time.time",
        "time.time_ns",
        "time.sleep",
        "asyncio.sleep",
        "datetime.now",
        "datetime.today",
        "datetime.utcnow",
        "date.today",
    }
)
_TIMEOUT_NAME = re.compile(r"timeout|deadline|join_s|reap_s|wait")
_TIMED_WAITS = frozenset({"wait", "join", "get", "result", "acquire", "poll"})


def _imported(tree: ast.AST) -> dict[str, str]:
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.asname or alias.name: alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            module = node.module.split(".")[-1]
            names |= {alias.asname or alias.name: f"{module}.{alias.name}" for alias in node.names}
    return names


def _qualified(node: ast.expr, imported: dict[str, str]) -> str | None:
    match node:
        case ast.Name(id=name):
            return imported.get(name, name)
        case ast.Attribute(value=value, attr=attr):
            owner = _qualified(value, imported)
            return None if owner is None else f"{owner.split('.')[-1]}.{attr}"
        case _:
            return None


def _yields_only(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    call = parents.get(id(node))
    return (
        isinstance(call, ast.Call)
        and call.func is node
        and [ast.unparse(argument) for argument in call.args] == ["0"]
    )


def real_time(source: str) -> list[str]:
    tree = ast.parse(source)
    imported = _imported(tree)
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    return [
        f"{node.lineno}: {ast.unparse(node)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Name | ast.Attribute)
        and _qualified(node, imported) in REAL_TIME
        and not isinstance(parents.get(id(node)), ast.Attribute)
        and not (_qualified(node, imported) == "asyncio.sleep" and _yields_only(node, parents))
    ]


def _seconds(node: ast.expr) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    return None


def _timeouts(call: ast.Call) -> Iterator[float | None]:
    for keyword in call.keywords:
        if keyword.arg and _TIMEOUT_NAME.search(keyword.arg):
            yield _seconds(keyword.value)
    function = call.func
    if isinstance(function, ast.Attribute) and function.attr in _TIMED_WAITS and call.args:
        yield _seconds(call.args[0])


def short_timeouts(source: str) -> list[str]:
    return [
        f"{node.lineno}: {ast.unparse(node)}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and any(0 < seconds < WAIT_S for seconds in _timeouts(node) if seconds is not None)
    ]


CLOCKED_LIBRARY_WAITS = {"should_see": "ui_harness.sees", "should_not_see": "ui_harness.hides"}
"""NiceGUI's own waits give up after a few tenths of a second of the real clock."""


def clocked_library_waits(source: str) -> list[str]:
    return [
        f"{node.lineno}: {node.func.attr}, use {CLOCKED_LIBRARY_WAITS[node.func.attr]}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in CLOCKED_LIBRARY_WAITS
    ]


def _test_files() -> list[str]:
    return sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("*.py")
        if path.name != HANG_GUARDS
    )


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("import time\nstarted = time.monotonic()\n", ["2: time.monotonic"]),
        ("from time import perf_counter as now\nnow()\n", ["2: now"]),
        ("import time\nclock = time.monotonic\n", ["2: time.monotonic"]),
        ("import time\ntime.sleep(0.3)\n", ["2: time.sleep"]),
        ("from datetime import UTC, datetime\nstamp = datetime.now(UTC)\n", ["2: datetime.now"]),
        ("import datetime\nday = datetime.date.today()\n", ["2: datetime.date.today"]),
        ("import asyncio\nasync def f():\n    await asyncio.sleep(0.05)\n", ["3: asyncio.sleep"]),
        ("import asyncio\nasync def f():\n    await asyncio.sleep(0)\n", []),
        ("from fakes import FakeClock\nclock = FakeClock()\nclock.advance(5)\n", []),
        ("import time\nfrom datetime import datetime\nwhen = datetime(2026, 1, 1)\n", []),
    ],
)
def test_reading_the_real_clock_or_sleeping_is_found(source: str, found: list[str]) -> None:
    assert real_time(source) == found


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("Runner(timeout_s=1.0)\n", ["1: Runner(timeout_s=1.0)"]),
        ("job.poll(timeout=0.1)\n", ["1: job.poll(timeout=0.1)"]),
        ("done.wait(0.5)\n", ["1: done.wait(0.5)"]),
        ("t.join(timeout=10)\n", ["1: t.join(timeout=10)"]),
        ("PumpTiming(join_s=0.05)\n", ["1: PumpTiming(join_s=0.05)"]),
        ("until(ready, deadline_s=5)\n", ["1: until(ready, deadline_s=5)"]),
        ("t.join(timeout=WAIT_S)\n", []),
        ("queue.get(timeout=0)\n", []),
        ("RemoteTiming(status_every_s=3600.0)\n", []),
        ("store.get('key')\n", []),
        ("clock.advance(0.5)\n", []),
    ],
)
def test_a_real_wait_shorter_than_the_hang_guard_is_found(source: str, found: list[str]) -> None:
    assert short_timeouts(source) == found


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("await user.should_see('Ready')\n", ["1: should_see, use ui_harness.sees"]),
        (
            "await env.user.should_not_see(marker='bulk')\n",
            ["1: should_not_see, use ui_harness.hides"],
        ),
        ("await sees(user, 'Ready')\n", []),
    ],
)
def test_waits_of_nicegui_that_give_up_by_the_clock_are_found(
    source: str, found: list[str]
) -> None:
    assert clocked_library_waits(source) == found


def test_no_test_waits_for_the_page_by_nicegui_s_clock() -> None:
    found = [
        f"{path}:{line}"
        for path in _test_files()
        for line in clocked_library_waits((ROOT / path).read_text(encoding="utf-8"))
    ]

    assert found == [], f"wait for the page through the hang guard instead: {found}"


def test_only_the_hang_guards_read_the_real_clock_or_sleep() -> None:
    found = [
        f"{path}:{line}"
        for path in _test_files()
        for line in real_time((ROOT / path).read_text(encoding="utf-8"))
    ]

    assert found == [], (
        "Drive time with a FakeClock or wait on an event; only tests/hang_guards.py may read the "
        f"real clock, to give up on a hung test: {found}"
    )


def test_no_test_hands_its_code_a_real_wait_shorter_than_the_hang_guard() -> None:
    found = [
        f"{path}:{line}"
        for path in _test_files()
        for line in short_timeouts((ROOT / path).read_text(encoding="utf-8"))
    ]

    assert found == [], (
        "A real wait shorter than WAIT_S decides the test by the machine's speed: let a FakeClock "
        f"or an event decide it, and give waits WAIT_S only as the hang guard: {found}"
    )
