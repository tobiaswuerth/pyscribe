"""Kept apart from checks.py because it needs mypy.

The nox environment that imports checks.py does not have mypy.
"""

import contextlib
import io
import multiprocessing
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from mypy import stubtest

ONE_OS_STUBS = {
    "pyaudiowpatch": "win32",
    "soundcard": "linux",
    "sounddevice": "darwin",
    "catap": "darwin",
}
PARTIAL_STUBS = ("stub does not have", "is not keyword-only", "metaclass differs")
"""What stubtest says of stubs that hold only what PyScribe calls, as meant; the rest is drift."""
STUBTEST_TIMEOUT_S = 600.0
"""stubtest compares all stubs in seconds; one that has not answered after this hangs."""
KILLED_END_S = 5.0
"""A killed process ends at once, but on a busy machine later than a short report timeout."""


def stubbed_modules(typings: Path) -> list[str]:
    modules: list[str] = []
    for entry in sorted(typings.iterdir()):
        if entry.suffix == ".pyi":
            modules.append(entry.stem)
        elif (entry / "__init__.pyi").exists():
            modules.append(entry.name)
        else:
            modules += [f"{entry.name}.{name}" for name in stubbed_modules(entry)]
    return modules


def stubtest_output(
    modules: Sequence[str], typings: Path, timeout_s: float = STUBTEST_TIMEOUT_S
) -> str:
    """Stubtest runs in a fresh interpreter, not in this process.

    mypy's model of the libraries, about two million objects, stays there instead of slowing the
    process that asked, such as a test run.
    """
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(
        target=_compare, args=(list(modules), typings, sender.send), daemon=True
    )
    child.start()
    sender.close()  # the child holds the only other copy, so its end shows on the pipe
    with receiver:
        if not receiver.poll(timeout_s):
            child.kill()
            child.join(KILLED_END_S)
            msg = f"stubtest gave no report within {timeout_s:g} s; run it alone to see where."
            raise TimeoutError(msg)
        try:
            report: str | None = receiver.recv()
        except EOFError:
            report = None
    child.join(timeout_s)
    if report is None:
        msg = f"stubtest ended (exit code {child.exitcode}) without a report; run it alone."
        raise RuntimeError(msg)
    return report


def _compare(modules: list[str], typings: Path, send: Callable[[str], object]) -> None:
    os.environ["MYPYPATH"] = str(typings)
    report = io.StringIO()
    with contextlib.redirect_stdout(report), contextlib.redirect_stderr(report):
        stubtest.test_stubs(
            stubtest.parse_options([*modules, "--ignore-missing-stub", "--concise"])
        )
    send(report.getvalue())


def stubs(
    root: Path,
    compare: Callable[[Sequence[str], Path], str] = stubtest_output,
    *,
    platform: str = sys.platform,
) -> list[str]:
    typings = root / "typings"
    here = [m for m in stubbed_modules(typings) if ONE_OS_STUBS.get(m, platform) == platform]
    lines = compare(here, typings).splitlines()
    return [
        f"typings: {line}; fix the stub to match the library."
        for line in lines
        if line.strip() and not any(known in line for known in PARTIAL_STUBS)
    ]
