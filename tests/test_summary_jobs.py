"""Windows job objects and POSIX process groups, which end a summarizer with all it started."""

import ctypes
import os
import sys
from pathlib import Path
from typing import Protocol

import pytest
from fakes import WAIT_S, FakeJobs, threads_end

from pyscribe.summary.process_tree import (
    CREATE_SUSPENDED,
    Done,
    OutputTooLongError,
    ProcessGroups,
    Tree,
    Win32Jobs,
    kill_group,
    load_win32_jobs,
)
from pyscribe.summary.prompt import SummaryError
from pyscribe.summary.runner import Runner

FAKE = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]
JOB, PROCESS = 7, 9
_TAKING = (
    "SetInformationJobObject",
    "AssignProcessToJobObject",
    "TerminateJobObject",
    "QueryInformationJobObject",
    "CloseHandle",
)


class _Call(Protocol):
    def __call__(self, *args: object) -> object: ...


class FakeLibrary(ctypes.CDLL):
    """Stands in for kernel32 and ntdll: each call is recorded, and answers as told."""

    def __init__(self, answers: dict[str, list[object]]) -> None:
        """Do not load a library: `answers` gives each function's results, the last repeated."""
        self.calls: list[tuple[object, ...]] = []
        for name, results in answers.items():
            setattr(self, name, self._function(name, results))

    def _function(self, name: str, results: list[object]) -> _Call:
        def call(*args: object) -> object:
            self.calls.append((name, *args))
            if name == "QueryInformationJobObject" and isinstance(args[2], ctypes._Pointer):
                args[2].contents.active_processes = (
                    results.pop(0) if len(results) > 1 else results[0]
                )
                return 1
            return results.pop(0) if len(results) > 1 else results[0]

        return call

    def named(self, name: str) -> list[tuple[object, ...]]:
        return [call[1:] for call in self.calls if call[0] == name]


def _kernel32(**answers: list[object]) -> FakeLibrary:
    defaults: dict[str, list[object]] = {
        "CreateJobObjectW": [JOB],
        "SetInformationJobObject": [1],
        "OpenProcess": [PROCESS],
        "AssignProcessToJobObject": [1],
        "TerminateJobObject": [1],
        "QueryInformationJobObject": [0],
        "CloseHandle": [1],
        "GetLastError": [5],
    }
    return FakeLibrary(defaults | answers)


def test_a_program_is_put_into_a_job_that_ends_its_processes_with_pyscribe() -> None:
    kernel32, ntdll = _kernel32(), FakeLibrary({"NtResumeProcess": [0]})

    job = Win32Jobs(kernel32, ntdll).start(4242)

    assert job == JOB
    assert kernel32.named("CreateJobObjectW") == [(None, None)]
    assert kernel32.named("OpenProcess") == [(0x0B01, 0, 4242)]  # end, join, set, resume
    assert kernel32.named("AssignProcessToJobObject") == [(JOB, PROCESS)]
    assert ntdll.named("NtResumeProcess") == [(PROCESS,)]  # it was started suspended
    assert kernel32.named("CloseHandle") == [(PROCESS,)]
    [(job_set, kind, limits, size)] = kernel32.named("SetInformationJobObject")
    assert job_set == JOB
    assert (kind, size) == (9, 144)
    assert isinstance(limits, ctypes._Pointer)
    assert limits.contents.basic.flags == 0x2000  # its processes end if PyScribe ends
    assert Win32Jobs.creation_flags == CREATE_SUSPENDED


@pytest.mark.parametrize(
    ("failing", "doing"),
    [
        ({"CreateJobObjectW": [None]}, "make a job"),
        ({"SetInformationJobObject": [0]}, "set up a job"),
        ({"OpenProcess": [None]}, "open"),
        ({"AssignProcessToJobObject": [0]}, "put into a job"),
    ],
)
def test_a_job_windows_refuses_says_why(failing: dict[str, list[object]], doing: str) -> None:
    kernel32 = _kernel32(**failing)

    with pytest.raises(
        OSError, match=rf"Windows could not {doing} the summarizer's process \(error 5\)\."
    ):
        Win32Jobs(kernel32, FakeLibrary({"NtResumeProcess": [0]})).start(4242)


def test_a_process_that_does_not_resume_is_refused_and_its_handle_closed() -> None:
    kernel32 = _kernel32()

    with pytest.raises(OSError, match="could not start"):
        Win32Jobs(kernel32, FakeLibrary({"NtResumeProcess": [0xC0000005]})).start(4242)

    assert kernel32.named("CloseHandle") == [(PROCESS,)]


def test_ending_a_job_waits_until_its_processes_are_gone() -> None:
    kernel32 = _kernel32(QueryInformationJobObject=[2, 1, 0, 0])

    Win32Jobs(kernel32, FakeLibrary({})).end(JOB)

    assert kernel32.named("TerminateJobObject") == [(JOB, 1)]
    asked = kernel32.named("QueryInformationJobObject")
    assert [(job, kind, size, rest) for job, kind, _, size, rest in asked] == [
        (JOB, 1, 48, None)  # its accounting, whose count of running processes comes to 0
    ] * 3
    assert kernel32.named("CloseHandle") == [(JOB,)]


def test_the_libraries_are_loaded_with_handles_as_wide_as_pointers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: dict[str, FakeLibrary] = {}

    def load(name: str) -> FakeLibrary:
        loaded[name] = _kernel32() if name == "kernel32" else FakeLibrary({"NtResumeProcess": [0]})
        return loaded[name]

    monkeypatch.setattr(ctypes, "CDLL", load)

    jobs = load_win32_jobs()

    assert isinstance(jobs, Win32Jobs)
    kernel32 = loaded["kernel32"]
    assert kernel32.CreateJobObjectW.restype is ctypes.c_void_p
    assert kernel32.OpenProcess.restype is ctypes.c_void_p
    handle, number, word = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    assert {name: getattr(kernel32, name).argtypes for name in _TAKING} == {
        "SetInformationJobObject": (handle, number, handle, word),
        "AssignProcessToJobObject": (handle, handle),
        "TerminateJobObject": (handle, word),
        "QueryInformationJobObject": (handle, number, handle, word, handle),
        "CloseHandle": (handle,),
    }
    assert loaded["ntdll"].NtResumeProcess.argtypes == (handle,)
    assert jobs.start(4242) == JOB  # with what it loaded


def test_posix_ends_the_whole_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))

    kill_group(4242)

    assert killed == [(-4242, 9)]


def test_posix_ignores_a_group_that_is_already_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(_pid: int, _sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", gone)

    kill_group(4242)


def test_a_program_windows_will_not_hold_is_not_left_running(tmp_path: Path) -> None:
    jobs = FakeJobs(refuse=True)

    with pytest.raises(SummaryError, match="Pi could not be started: Windows could not make a job"):
        Runner(timeout_s=WAIT_S, jobs=jobs).run(FAKE, b"", cwd=str(tmp_path), env=None, label="Pi")


def _tree(jobs: FakeJobs, folder: Path) -> Tree:
    return Tree(FAKE, cwd=str(folder), env=None, jobs=jobs)


def test_output_up_to_the_limit_is_kept_and_a_byte_more_is_refused(tmp_path: Path) -> None:
    size = len(_tree(FakeJobs(), tmp_path).finish(b"", timeout_s=WAIT_S, limit=1 << 20).stdout)
    jobs = FakeJobs()

    kept = _tree(FakeJobs(), tmp_path).finish(b"", timeout_s=WAIT_S, limit=size)
    with pytest.raises(OutputTooLongError):
        _tree(jobs, tmp_path).finish(b"", timeout_s=WAIT_S, limit=size - 1)

    assert len(kept.stdout) == size
    assert [type(pid) for pid in jobs.started] == [int]
    assert jobs.ended == jobs.started  # once, though both the limit and the end of the run end it


def test_error_output_past_the_limit_is_refused_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "crash")  # 21 bytes on its error output

    with pytest.raises(OutputTooLongError):
        _tree(FakeJobs(), tmp_path).finish(b"", timeout_s=WAIT_S, limit=5)


def test_a_program_that_ends_without_reading_its_input_is_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_DEAF", "1")

    with threads_end():
        done = _tree(FakeJobs(), tmp_path).finish(b"x" * (8 << 20), timeout_s=WAIT_S, limit=1 << 20)

    assert done == Done(0, b"", b"")


def test_a_job_whose_processes_do_not_end_is_closed_after_its_wait() -> None:
    kernel32 = _kernel32(QueryInformationJobObject=[3])  # three processes, for good

    Win32Jobs(kernel32, FakeLibrary({}), reap_s=0.05).end(JOB)

    assert len(kernel32.named("QueryInformationJobObject")) == 5  # a hundredth apart
    assert kernel32.named("CloseHandle") == [(JOB,)]


def test_posix_holds_a_program_by_the_session_it_leads(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))
    groups = ProcessGroups()

    group = groups.start(4242)
    groups.end(group)

    assert (groups.new_session, groups.creation_flags) == (True, 0)
    assert killed == [(-4242, 9)]
