"""The one module of the tests that reads the real clock (test_repo_time.py checks this).

Tests wait for events, never for time. A hang guard gives up on a wait that should have ended long
before, so that a hang fails as an assertion that names what was awaited.
"""

import asyncio
import faulthandler
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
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
LIST_PROCESSES_AFTER_S = 5.0
IMPATIENT_S = 0.5
"""How long code waits here for an engine that never ends by itself: longer changes no result."""
POLL_S = 0.01
PAGE_POLL_S = 0.05
PYTHON = str(Path(sys.base_prefix) / "python.exe") if sys.platform == "win32" else sys.executable
"""Runs as the process that is started. On Windows the python.exe of a virtual environment starts
another one: a test that saw one of the two end knew nothing of the other."""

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


def running_processes() -> str:
    try:
        if sys.platform == "win32":
            listed = subprocess.run(
                [
                    r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
                    "-NoProfile",
                    "-Command",
                    (
                        "Get-CimInstance Win32_Process | Select-Object ProcessId,"
                        "ParentProcessId,Name,CreationDate,CommandLine | Format-Table -AutoSize"
                        " | Out-String -Width 400"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=WAIT_S,
                check=False,
                # It leaves a start-up file in a home that holds AppData, as a test's may.
                env=os.environ | {"USERPROFILE": tempfile.gettempdir()},
            )
        else:
            listed = subprocess.run(
                ["/bin/ps", "-eo", "pid,ppid,etime,args"],
                capture_output=True,
                text=True,
                timeout=WAIT_S,
                check=False,
            )
    except (OSError, subprocess.SubprocessError) as error:
        return f"no list of processes: {error}"
    return listed.stdout


@contextmanager
def threads_end() -> Iterator[None]:
    """Work a test leaves running goes on into later tests, and what it covers depends on timing."""
    before = set(threading.enumerate())
    try:
        yield
    finally:
        deadline = time.monotonic() + WAIT_S
        left = set(threading.enumerate()) - before
        for thread in left:
            thread.join(max(0.0, min(LIST_PROCESSES_AFTER_S, deadline - time.monotonic())))
        if lingering := [thread.name for thread in left if thread.is_alive()]:
            # On Windows a hang past pytest-timeout ends the worker, and with it what pytest
            # captured: this goes to the worker's own stderr, which CI keeps.
            report = (
                f"\nThreads left running by the test: {lingering}; processes now (worker "
                f"{os.getpid()}):\n{running_processes()}\n"
            )
            os.write(2, report.encode("utf-8", "replace"))
        for thread in left:
            joined(
                thread,
                within=max(0.0, deadline - time.monotonic()),
                what=f"{thread.name}, which the test left running",
            )


if sys.platform == "win32":
    import _winapi

    type _Reference = int

    def _refer(pid: int) -> _Reference | None:
        synchronize, terminate, inherit_handle = 0x00100000, 0x0001, False
        no_such_process = 87
        try:
            return _winapi.OpenProcess(synchronize | terminate, inherit_handle, pid)
        except OSError as error:
            if error.winerror != no_such_process:
                raise
            return None

    def _ended(process: _Reference, within: float) -> bool:
        return _winapi.WaitForSingleObject(process, round(within * 1000)) == _winapi.WAIT_OBJECT_0

    def _kill(process: _Reference) -> None:
        with suppress(PermissionError):
            _winapi.TerminateProcess(process, 1)

    def _release(process: _Reference) -> None:
        _winapi.CloseHandle(process)

elif sys.platform == "linux":
    import select

    type _Reference = int

    def _refer(pid: int) -> _Reference | None:
        try:
            return os.pidfd_open(pid)
        except ProcessLookupError:
            return None

    def _ended(process: _Reference, within: float) -> bool:
        ending = select.poll()
        ending.register(process, select.POLLIN)
        return bool(ending.poll(round(within * 1000)))

    def _kill(process: _Reference) -> None:
        with suppress(ProcessLookupError):
            signal.pidfd_send_signal(process, signal.SIGKILL)

    def _release(process: _Reference) -> None:
        os.close(process)

else:
    import select

    type _Reference = tuple[select.kqueue, int]

    def _refer(pid: int) -> _Reference | None:
        ending = select.kqueue()
        exit_of = select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD, select.KQ_NOTE_EXIT)
        try:
            ending.control([exit_of], 0)
        except ProcessLookupError:
            ending.close()
            return None
        return ending, pid

    def _ended(process: _Reference, within: float) -> bool:
        return bool(process[0].control(None, 1, within))

    def _kill(process: _Reference) -> None:
        with suppress(ProcessLookupError):
            os.kill(process[1], signal.SIGKILL)

    def _release(process: _Reference) -> None:
        process[0].close()


class Watched:
    """A process the system refers to, not its id: a later process may get the id once it ended.

    Make one while the process runs, or before its id is free: right after it was started, or
    while it is known to wait.
    """

    def __init__(self, pid: int) -> None:
        self._process = _refer(pid)

    def end(self) -> None:
        if self._process is not None:
            _kill(self._process)

    def ends(self) -> bool:
        """Wait for it to end; end it if it does not, so a failing test leaves nothing."""
        process, self._process = self._process, None
        if process is None:
            return True
        try:
            if _ended(process, WAIT_S):
                return True
            _kill(process)
            return False
        finally:
            _release(process)


def watched_once_written(pid_file: Path) -> Watched:
    wait_until(pid_file.exists, what=f"the fake program to write {pid_file.name}")
    return Watched(int(pid_file.read_text(encoding="utf-8")))
