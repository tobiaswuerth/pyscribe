"""The one module of the tests that reads the real clock (test_repo_time.py checks this).

Tests wait for events, never for time. A hang guard gives up on a wait that should have ended long
before, so that a hang fails as an assertion that names what was awaited.
"""

import asyncio
import faulthandler
import os
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NoReturn, Protocol

WAIT_S = 20.0
"""The longest a test waits for one thing. Shorter than the time pytest-timeout gives a test, so a
hang fails as an assertion that names what was awaited: on Windows the timeout itself ends the
whole xdist worker, and CI shows only "worker crashed" (test_repo_waits.py checks this)."""
SESSION_WAIT_S = 60.0
"""The longest a test waits for a whole inner pytest session, which starts several Python
processes: a busy machine slowed one from 5 s past WAIT_S (test_repo_waits.py keeps it there)."""
SESSION_TIMEOUT_S = 90.0
"""What pytest-timeout gives a test that runs an inner pytest session."""
HANG_S = 3 * WAIT_S
"""How long a fake program that never answers runs: past the hang guard of every wait for one
thing, and then it ends, so a test that failed to stop it leaves nothing for long."""
POLL_S = 0.01
PAGE_POLL_S = 0.05

type Clock = Callable[[], float]


def hang() -> None:
    time.sleep(HANG_S)


def thread_stacks() -> str:
    with tempfile.TemporaryFile() as dump:
        faulthandler.dump_traceback(dump, all_threads=True)
        dump.seek(0)
        return dump.read().decode("utf-8", "replace")


def _give_up(what: str) -> NoReturn:
    msg = f"{what}; every thread then:\n{thread_stacks()}"
    raise AssertionError(msg)


class Sending[T](Protocol):
    def send(self, sent: T, /) -> None: ...


_overdue: list[str] = []


def wait_released(event: threading.Event, what: str, *, within: float = WAIT_S) -> None:
    """Wait inside a fake for the test to set the event.

    The code under test may catch an error raised here, so an event the test never set fails the
    test when it ends (conftest.py).
    """
    if not event.wait(within):
        _overdue.append(f"{what}; every thread then:\n{thread_stacks()}")


def take_overdue() -> list[str]:
    taken = _overdue.copy()
    _overdue.clear()
    return taken


class Started(Protocol):
    @property
    def pid(self) -> int | None: ...


def started_pid(process: Started) -> int:
    pid = process.pid
    assert pid is not None, "the process has no pid: it never started"
    return pid


class Joinable(Protocol):
    @property
    def name(self) -> str: ...
    def join(self, timeout: float | None = None, /) -> None: ...
    def is_alive(self) -> bool: ...


class Receiving[T](Protocol):
    def poll(self, timeout: float, /) -> bool: ...
    def recv(self) -> T: ...


def received[T](pipe: Receiving[T]) -> T:
    if not pipe.poll(WAIT_S):
        _give_up("the other process sent nothing")
    return pipe.recv()


def _eventually(predicate: Callable[[], bool], *, clock: Clock = time.monotonic) -> bool:
    deadline = clock() + WAIT_S
    while not predicate():
        if clock() >= deadline:
            return False
        threading.Event().wait(POLL_S)
    return True


def wait_until(predicate: Callable[[], bool], *, what: str, clock: Clock = time.monotonic) -> None:
    if not _eventually(predicate, clock=clock):
        _give_up(what)


def joined(thread: Joinable, *, within: float = WAIT_S, what: str | None = None) -> None:
    thread.join(within)
    if thread.is_alive():
        _give_up(f"{what or thread.name} still runs")


async def poll(
    predicate: Callable[[], bool],
    between: Callable[[], Awaitable[None]] | None = None,
    *,
    clock: Clock = time.monotonic,
    what: str = "condition not met",
) -> None:
    deadline = clock() + WAIT_S
    while not predicate():
        if clock() >= deadline:
            _give_up(what)
        await asyncio.sleep(PAGE_POLL_S)
        if between is not None:
            await between()


def guarded[T](
    function: Callable[[], T], *, raising: type[Exception] | tuple[type[Exception], ...] = ()
) -> T:
    """Call function on a thread of its own, so a call that hangs fails the test, naming itself.

    An error of the type the test expects is raised again here; any other fails the test as an
    error on a thread.
    """
    results: list[T] = []
    errors: list[Exception] = []

    def call() -> None:
        try:
            results.append(function())
        except raising as error:
            errors.append(error)

    thread = threading.Thread(target=call, name=f"guarded:{function!r}", daemon=True)
    thread.start()
    joined(thread, what=f"the call of {function!r}")
    if errors:
        raise errors[0]
    if not results:
        msg = f"{function!r} raised an error the test did not expect; it is reported above"
        raise AssertionError(msg)
    return results[0]


@contextmanager
def threads_end() -> Iterator[None]:
    """Work a test leaves running goes on into later tests, and what it covers depends on timing."""
    before = set(threading.enumerate())
    try:
        yield
    finally:
        deadline = time.monotonic() + WAIT_S
        for thread in set(threading.enumerate()) - before:
            joined(
                thread,
                within=max(0.0, deadline - time.monotonic()),
                what=f"{thread.name}, which the test left running",
            )


if sys.platform == "win32":
    import _winapi

    def process_ends(pid: int) -> bool:
        """Wait for a process to end; kill it if it does not, so a failing test leaves nothing."""
        synchronize, terminate, inherit_handle = 0x00100000, 0x0001, False
        try:
            handle = _winapi.OpenProcess(synchronize | terminate, inherit_handle, pid)
        except OSError:
            return True
        try:
            if _winapi.WaitForSingleObject(handle, round(WAIT_S * 1000)) == _winapi.WAIT_OBJECT_0:
                return True
            _winapi.TerminateProcess(handle, 1)
            return False
        finally:
            _winapi.CloseHandle(handle)

else:

    def _zombie(pid: int) -> bool:
        """Whether the process ended and waits to be reaped; Linux says, macOS has no /proc."""
        try:
            return ") Z " in Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        except OSError:
            return False

    def _gone(pid: int) -> bool:
        try:
            os.kill(pid, 0)  # signal 0 only checks that the process exists
        except ProcessLookupError:
            return True
        return _zombie(pid)

    def process_ends(pid: int) -> bool:
        """Wait for a process to end; kill it if it does not, so a failing test leaves nothing."""
        if _eventually(lambda: _gone(pid)):
            return True
        os.kill(pid, signal.SIGKILL)
        return False
