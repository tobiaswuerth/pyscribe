"""A summarizer's program with every process it starts, all ended together when its run ends.

A program may leave a process behind (an update check in the background) that holds its output
open, or the folder it ran in. On Windows the program starts suspended in a job object, so all it
starts is in the job too; on POSIX it leads a session of its own, whose process group is killed.
"""

import ctypes
import io
import os
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import IO, TYPE_CHECKING, ClassVar, Protocol

if TYPE_CHECKING:
    from _ctypes import _CDataType

_SIGKILL = 9
_REAP_S = 10.0
"""How long the output may take to end once every process of the run was killed."""
_CHUNK = 1 << 16
CREATE_SUSPENDED = 0x4
_KILL_ON_JOB_CLOSE = 0x2000
"""Also ends the job's processes if PyScribe itself ends without ending them."""
_EXTENDED_LIMIT_INFORMATION = 9
_PROCESS_ID_LIST = 3
_MOST_PROCESSES = 256
"""Process ids asked of a job at most: a summarizer starts a handful."""
_SYNCHRONIZE = 0x00100000
"""The right to wait for a process to be gone."""
_PROCESS_RIGHTS = 0x0001 | 0x0100 | 0x0200 | 0x0800
"""Terminate, set quota (to join a job), set information and suspend/resume."""
_NOT_INHERITED = 0
"""OpenProcess's bInheritHandle: the handle is PyScribe's alone."""

type _Fields = Sequence[tuple[str, type[_CDataType]] | tuple[str, type[_CDataType], int]]
"""A structure's fields, as ctypes takes them."""


class _Limits(ctypes.Structure):
    _fields_: ClassVar[_Fields] = (
        ("per_process_user_time", ctypes.c_int64),
        ("per_job_user_time", ctypes.c_int64),
        ("flags", ctypes.c_uint32),
        ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t),
        ("active_processes", ctypes.c_uint32),
        ("affinity", ctypes.c_size_t),
        ("priority_class", ctypes.c_uint32),
        ("scheduling_class", ctypes.c_uint32),
    )


class _ExtendedLimits(ctypes.Structure):
    _fields_: ClassVar[_Fields] = (
        ("basic", _Limits),
        ("io", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    )


class _ProcessIds(ctypes.Structure):
    _fields_: ClassVar[_Fields] = (
        ("assigned", ctypes.c_uint32),
        ("listed", ctypes.c_uint32),
        ("ids", ctypes.c_size_t * _MOST_PROCESSES),
    )


class Jobs(Protocol):
    """How a run holds its program and all the program starts: a job of each run's own."""

    creation_flags: int
    """How the program is started, so that it starts nothing before it is in its job."""
    new_session: bool
    """Whether the program leads a session of its own (POSIX)."""

    def start(self, pid: int) -> int:
        """Put the program into a new job, let it run, and return the job."""
        ...

    def end(self, job: int) -> None:
        """End every process in the job, and the job."""
        ...


class ProcessGroups:
    """POSIX: the program leads a session of its own, and its process group is the job."""

    creation_flags = 0
    new_session = True

    def start(self, pid: int) -> int:
        return pid

    def end(self, job: int) -> None:
        kill_group(job)


class Win32Jobs:
    """Job objects through kernel32 and ntdll, as `load_win32_jobs` loads them."""

    creation_flags = CREATE_SUSPENDED
    new_session = False

    def __init__(
        self, kernel32: ctypes.CDLL, ntdll: ctypes.CDLL, *, reap_s: float = _REAP_S
    ) -> None:
        """`reap_s` is how long `end` waits for the job's processes to be gone."""
        self._kernel32 = kernel32
        self._ntdll = ntdll
        self._reap_s = reap_s

    def start(self, pid: int) -> int:
        kernel32 = self._kernel32
        job = self._checked(kernel32.CreateJobObjectW(None, None), "make a job")
        limits = _ExtendedLimits(basic=_Limits(flags=_KILL_ON_JOB_CLOSE))
        info = (_EXTENDED_LIMIT_INFORMATION, ctypes.pointer(limits), ctypes.sizeof(limits))
        self._checked(kernel32.SetInformationJobObject(job, *info), "set up a job")
        process = self._checked(kernel32.OpenProcess(_PROCESS_RIGHTS, _NOT_INHERITED, pid), "open")
        try:
            self._checked(kernel32.AssignProcessToJobObject(job, process), "put into a job")
            self._checked(self._ntdll.NtResumeProcess(process) == 0, "start")
        finally:
            kernel32.CloseHandle(process)
        return job

    def end(self, job: int) -> None:
        """End the job's processes and wait until each is gone: until then it holds its folder.

        A process is gone once Windows closed its handles, which the job counts a moment later.
        """
        kernel32 = self._kernel32
        held = [
            process
            for pid in self._processes(job)
            if (process := kernel32.OpenProcess(_SYNCHRONIZE, _NOT_INHERITED, pid))
        ]
        kernel32.TerminateJobObject(job, 1)
        deadline = time.monotonic() + self._reap_s
        for process in held:
            kernel32.WaitForSingleObject(
                process, round(max(0.0, deadline - time.monotonic()) * 1000)
            )
            kernel32.CloseHandle(process)
        kernel32.CloseHandle(job)

    def _processes(self, job: int) -> list[int]:
        """Return the ids of the job's processes; none if Windows cannot say."""
        ids = _ProcessIds()
        info = (_PROCESS_ID_LIST, ctypes.pointer(ids), ctypes.sizeof(ids), None)
        self._kernel32.QueryInformationJobObject(job, *info)
        return list(ids.ids[: ids.listed])

    def _checked(self, result: object, doing: str) -> int:
        """Return a handle or a success; zero is the call failing, the reason kept by Windows."""
        if not isinstance(result, int) or not result:
            code = self._kernel32.GetLastError()
            msg = f"Windows could not {doing} the summarizer's process (error {code})."
            raise OSError(msg)
        return result


def load_win32_jobs() -> Win32Jobs:
    """Load what job objects need, with handles as wide as pointers."""
    kernel32 = ctypes.CDLL("kernel32")
    handle = ctypes.c_void_p
    kernel32.CreateJobObjectW.restype = handle
    kernel32.OpenProcess.restype = handle
    kernel32.SetInformationJobObject.argtypes = (handle, ctypes.c_int, handle, ctypes.c_uint32)
    kernel32.AssignProcessToJobObject.argtypes = (handle, handle)
    kernel32.TerminateJobObject.argtypes = (handle, ctypes.c_uint32)
    kernel32.QueryInformationJobObject.argtypes = (
        handle,
        ctypes.c_int,
        handle,
        ctypes.c_uint32,
        handle,
    )
    kernel32.WaitForSingleObject.argtypes = (handle, ctypes.c_uint32)
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.CloseHandle.argtypes = (handle,)
    ntdll = ctypes.CDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = (handle,)
    return Win32Jobs(kernel32, ntdll)


@dataclass(frozen=True, slots=True)
class Done:
    returncode: int
    stdout: bytes
    stderr: bytes


class OutputTooLongError(RuntimeError):
    """The program wrote more than the limit; it was ended."""


class _Reader:
    """Reads one output of the program in a thread of its own, keeping at most `limit` bytes."""

    def __init__(self, stream: IO[bytes], limit: int, over: Callable[[], None]) -> None:
        self._stream = stream
        self._limit = limit
        self._over = over
        self.data = bytearray()
        self.too_long = False
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        with self._stream:
            while chunk := self._stream.read(_CHUNK):
                if len(self.data) + len(chunk) > self._limit:
                    self.too_long = True
                    self._over()
                    return
                self.data += chunk

    def drain(self) -> None:
        """Wait until the output ends, as it does once every process holding it ended.

        A process that escaped the run (a POSIX one that left its session) may hold it open
        longer: what the program wrote before it ended is read by then.
        """
        self._thread.join(timeout=_REAP_S)


class Tree:
    """A program and all it starts; `end` ends them all, at any time and more than once."""

    def __init__(
        self, argv: Sequence[str], *, cwd: str, env: dict[str, str] | None, jobs: Jobs
    ) -> None:
        """Start the program, its processes held by `jobs`."""
        self._process = subprocess.Popen(  # noqa: S603 - argv list, no shell; a summarizer
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=jobs.new_session,
            creationflags=jobs.creation_flags,
        )
        self._lock = threading.Lock()
        self._ended = False
        try:
            self._end_all = partial(jobs.end, jobs.start(self._process.pid))
        except OSError:
            self._process.kill()
            self._process.communicate(timeout=_REAP_S)  # closes its pipes too
            raise

    def finish(self, data: bytes, *, timeout_s: float, limit: int) -> Done:
        """Give the program `data`, read its output until it ends, then end all it started.

        Raises TimeoutExpired once `timeout_s` passes, OutputTooLongError past `limit` bytes.
        """
        process = self._process
        out = _Reader(process.stdout or io.BytesIO(), limit, self.end)
        err = _Reader(process.stderr or io.BytesIO(), limit, self.end)
        feeding = (process.stdin or io.BytesIO(), data)
        threading.Thread(target=_feed, args=feeding, daemon=True).start()
        try:
            returncode = process.wait(timeout=timeout_s)
        finally:
            self.end()  # what it left behind would hold the output open
            out.drain()
            err.drain()
        if out.too_long or err.too_long:
            raise OutputTooLongError
        return Done(returncode, bytes(out.data), bytes(err.data))

    def end(self) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
        self._end_all()
        with suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=_REAP_S)


def _feed(stdin: IO[bytes], data: bytes) -> None:
    """Write the program's input; a program that ends without reading it all just gets less."""
    with suppress(OSError), stdin:
        stdin.write(data)


def kill_group(pid: int) -> None:
    """End the group the program leads: it has a session of its own, so its pid is the group id."""
    with suppress(ProcessLookupError):
        os.kill(-pid, _SIGKILL)
