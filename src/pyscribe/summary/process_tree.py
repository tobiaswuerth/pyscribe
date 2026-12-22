# A program may leave a process behind (an update check in the background) that holds its output
# open, or the folder it ran in. On Windows the program starts suspended in a job object, so all it
# starts is in the job too; on POSIX it leads a session of its own, whose process group is killed.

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

from pyscribe.summary.pipes import (
    CancellingStopper,
    InputWriter,
    OutputReader,
    PipeThread,
    PollingStopper,
    Stopper,
)

if TYPE_CHECKING:
    from _ctypes import _CDataType

_SIGKILL = 9
_REAP_S = 10.0
CREATE_SUSPENDED = 0x4
_KILL_ON_JOB_CLOSE = 0x2000
"""Also ends the job's processes if PyScribe itself ends without ending them."""
_EXTENDED_LIMIT_INFORMATION = 9
_PROCESS_ID_LIST = 3
_MOST_PROCESSES = 256
"""Process ids asked of a job at most: a summarizer starts a handful."""
_SYNCHRONIZE = 0x00100000
"""The right to wait for a process to be gone."""
_QUERY_LIMITED_INFORMATION = 0x1000
_PROCESS_RIGHTS = 0x0001 | 0x0100 | 0x0200 | 0x0800
"""Terminate, set quota (to join a job), set information and suspend/resume."""
_NOT_INHERITED = 0
"""OpenProcess's bInheritHandle: the handle is PyScribe's alone."""

type _Fields = Sequence[tuple[str, type[_CDataType]] | tuple[str, type[_CDataType], int]]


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
    creation_flags: int
    """How the program is started, so that it starts nothing before it is in its job."""
    new_session: bool
    output_wait_s: float
    """The longest that reading what a program left in its pipes may take once it has ended."""

    def start(self, pid: int) -> int:
        """Put the program into a new job, let it run, and return the job."""
        ...

    def end(self, job: int) -> None: ...

    def stopper(self) -> Stopper:
        """How a read of the program's output is stopped on this system."""
        ...


class ProcessGroups:
    """POSIX: the program leads a session of its own, and its process group is the job."""

    creation_flags = 0
    new_session = True
    output_wait_s = _REAP_S

    def start(self, pid: int) -> int:
        return pid

    def end(self, job: int) -> None:
        kill_group(job)

    def stopper(self) -> Stopper:
        return PollingStopper()


class Win32Jobs:
    creation_flags = CREATE_SUSPENDED
    new_session = False

    def __init__(
        self,
        kernel32: ctypes.CDLL,
        ntdll: ctypes.CDLL,
        *,
        reap_s: float = _REAP_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._kernel32 = kernel32
        self._ntdll = ntdll
        self._reap_s = reap_s
        self.output_wait_s = reap_s
        self._clock = clock

    def start(self, pid: int) -> int:
        kernel32 = self._kernel32
        job = self._checked(kernel32.CreateJobObjectW(None, None), "make a job")
        try:
            self._admit(job, pid)
        except BaseException:
            kernel32.CloseHandle(job)
            raise
        return job

    def _admit(self, job: int, pid: int) -> None:
        kernel32 = self._kernel32
        limits = _ExtendedLimits(basic=_Limits(flags=_KILL_ON_JOB_CLOSE))
        info = (_EXTENDED_LIMIT_INFORMATION, ctypes.pointer(limits), ctypes.sizeof(limits))
        self._checked(kernel32.SetInformationJobObject(job, *info), "set up a job")
        process = self._checked(kernel32.OpenProcess(_PROCESS_RIGHTS, _NOT_INHERITED, pid), "open")
        try:
            self._checked(kernel32.AssignProcessToJobObject(job, process), "put into a job")
            self._checked(self._ntdll.NtResumeProcess(process) == 0, "start")
        finally:
            kernel32.CloseHandle(process)

    def end(self, job: int) -> None:
        """Until each process is gone it holds its folder.

        A process is gone once Windows closed its handles, which the job counts a moment later.
        """
        kernel32 = self._kernel32
        held = [process for pid in self._processes(job) if (process := self._member(job, pid))]
        kernel32.TerminateJobObject(job, 1)
        kernel32.CloseHandle(job)  # kill-on-close ends what terminating the job did not
        deadline = self._clock() + self._reap_s
        for process in held:
            kernel32.WaitForSingleObject(process, round(max(0.0, deadline - self._clock()) * 1000))
            kernel32.CloseHandle(process)

    def stopper(self) -> Stopper:
        return CancellingStopper(self._kernel32)

    def _member(self, job: int, pid: int) -> int | None:
        kernel32 = self._kernel32
        rights = _SYNCHRONIZE | _QUERY_LIMITED_INFORMATION
        process: int | None = kernel32.OpenProcess(rights, _NOT_INHERITED, pid)
        if not process:
            return None
        inside = ctypes.c_int()
        told = kernel32.IsProcessInJob(process, job, ctypes.pointer(inside))
        if inside.value or not told:  # its id came from the job: waiting for a stranger costs less
            return process
        kernel32.CloseHandle(process)
        return None

    def _processes(self, job: int) -> list[int]:
        ids = _ProcessIds()
        info = (_PROCESS_ID_LIST, ctypes.pointer(ids), ctypes.sizeof(ids), None)
        self._kernel32.QueryInformationJobObject(job, *info)
        return list(ids.ids[: ids.listed])

    def _checked(self, result: object, doing: str) -> int:
        """Zero is the call failing, the reason kept by Windows."""
        if not isinstance(result, int) or not result:
            code = self._kernel32.GetLastError()
            msg = f"Windows could not {doing} the summarizer's process (error {code})."
            raise OSError(msg)
        return result


def load_win32_jobs() -> Win32Jobs:
    # Handles are as wide as pointers.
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
    kernel32.IsProcessInJob.argtypes = (handle, handle, ctypes.POINTER(ctypes.c_int))
    kernel32.WaitForSingleObject.argtypes = (handle, ctypes.c_uint32)
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.CloseHandle.argtypes = (handle,)
    kernel32.OpenThread.restype = handle
    kernel32.OpenThread.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel32.GetCurrentThreadId.restype = ctypes.c_uint32
    kernel32.CancelSynchronousIo.argtypes = (handle,)
    kernel32.PeekNamedPipe.argtypes = (handle, handle, ctypes.c_uint32, handle, handle, handle)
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


class OutputUnfinishedError(RuntimeError):
    """The program ended, but what it left in its pipes was not read in time."""


type ExitWait = Callable[[subprocess.Popen[bytes], float], int]


def wait_for_exit(process: subprocess.Popen[bytes], timeout_s: float) -> int:
    return process.wait(timeout=timeout_s)


class Tree:
    def __init__(
        self, argv: Sequence[str], *, cwd: str, env: dict[str, str] | None, jobs: Jobs
    ) -> None:
        self._process = subprocess.Popen(  # noqa: S603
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
        self._output_wait_s = jobs.output_wait_s
        self._stopper = jobs.stopper
        try:
            self._end_all = partial(jobs.end, jobs.start(self._process.pid))
        except BaseException:
            self._process.kill()
            self._process.communicate(timeout=_REAP_S)  # closes its pipes too
            raise

    def finish(
        self, data: bytes, *, timeout_s: float, limit: int, wait: ExitWait = wait_for_exit
    ) -> Done:
        process = self._process
        stdin, stdout, stderr = (
            s or io.BytesIO() for s in (process.stdin, process.stdout, process.stderr)
        )
        untaken: list[IO[bytes]] = [stdin, stdout, stderr]  # each thread closes the pipe it takes
        threads: list[PipeThread] = []
        try:
            threads.append(out := OutputReader(stdout, limit, self.end, self._stopper()))
            untaken.remove(stdout)
            threads.append(err := OutputReader(stderr, limit, self.end, self._stopper()))
            untaken.remove(stderr)
            threads.append(InputWriter(stdin, data, self._stopper()))
        except BaseException:
            try:
                self._end_with(threads)
            finally:
                for pipe in untaken:
                    pipe.close()
            raise
        try:
            returncode = wait(process, timeout_s)
        finally:
            self._end_with(threads)
        if out.too_long or err.too_long:
            raise OutputTooLongError
        if not (out.whole and err.whole):
            raise OutputUnfinishedError
        return Done(returncode, bytes(out.data), bytes(err.data))

    def _end_with(self, threads: Sequence[PipeThread]) -> None:
        try:
            self.end()  # first, so that all of its output is in the pipes
        finally:
            for thread in threads:
                thread.stop(self._output_wait_s)

    def end(self) -> None:
        with self._lock:
            if self._ended:
                return
            self._ended = True
            try:
                self._end_all()
            finally:
                with suppress(subprocess.TimeoutExpired):
                    self._process.wait(timeout=_REAP_S)


def kill_group(pid: int) -> None:
    # The program has a session of its own, so its pid is the group id. macOS refuses permission
    # where a group holds only processes that ended and were not reaped yet.
    with suppress(ProcessLookupError, PermissionError):
        os.kill(-pid, _SIGKILL)
