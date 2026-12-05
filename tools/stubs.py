"""The check that hand-written library stubs in typings/ still match the installed libraries.

Kept apart from checks.py because it needs mypy, which the nox environment that imports
checks.py does not have.
"""

import contextlib
import io
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from mypy import stubtest

ONE_OS_STUBS = {
    "pyaudiowpatch": "win32",
    "soundcard": "linux",
    "sounddevice": "darwin",
    "catap": "darwin",
}
"""Stubbed libraries that install on one OS only; the stubs are checked where they install."""
PARTIAL_STUBS = ("stub does not have", "is not keyword-only", "metaclass differs")
"""What stubtest says of stubs that hold only what PyScribe calls, as meant; the rest is drift."""


def stubbed_modules(typings: Path) -> list[str]:
    """Name the libraries the stubs in the folder describe, with namespace packages spelled out."""
    modules: list[str] = []
    for entry in sorted(typings.iterdir()):
        if entry.suffix == ".pyi":
            modules.append(entry.stem)
        elif (entry / "__init__.pyi").exists():
            modules.append(entry.name)
        else:
            modules += [f"{entry.name}.{name}" for name in stubbed_modules(entry)]
    return modules


def stubtest_output(modules: Sequence[str], typings: Path) -> str:
    """Compare the stubs with the installed libraries and return what stubtest reports."""
    report = io.StringIO()
    options = stubtest.parse_options([*modules, "--ignore-missing-stub", "--concise"])
    with (
        contextlib.redirect_stdout(report),
        contextlib.redirect_stderr(report),
        _environment(MYPYPATH=str(typings)),
    ):
        stubtest.test_stubs(options)
    return report.getvalue()


@contextlib.contextmanager
def _environment(**changes: str) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in changes}
    os.environ.update(changes)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def stubs(root: Path, compare: Callable[[Sequence[str], Path], str] = stubtest_output) -> list[str]:
    """Report where a hand-written stub in typings/ disagrees with the library it describes."""
    typings = root / "typings"
    here = [
        m for m in stubbed_modules(typings) if ONE_OS_STUBS.get(m, sys.platform) == sys.platform
    ]
    lines = compare(here, typings).splitlines()
    return [
        f"typings: {line}; fix the stub to match the library."
        for line in lines
        if line.strip() and not any(known in line for known in PARTIAL_STUBS)
    ]
