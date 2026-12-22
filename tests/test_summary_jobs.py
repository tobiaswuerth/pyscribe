import ctypes
import os
from typing import Protocol

import pytest
from fakes import FakeClock

from pyscribe.summary.pipes import CancellingStopper, PollingStopper
from pyscribe.summary.process_tree import (
    CREATE_SUSPENDED,
    ProcessGroups,
    Win32Jobs,
    kill_group,
    load_win32_jobs,
)

JOB, PROCESS = 7, 9
_TAKING = (
    "SetInformationJobObject",
    "AssignProcessToJobObject",
    "TerminateJobObject",
    "QueryInformationJobObject",
    "IsProcessInJob",
    "WaitForSingleObject",
    "CloseHandle",
    "OpenThread",
    "CancelSynchronousIo",
    "PeekNamedPipe",
)


class _Call(Protocol):
    def __call__(self, *args: object) -> object: ...


class FakeLibrary(ctypes.CDLL):
    def __init__(self, answers: dict[str, list[object]]) -> None:
        self.calls: list[tuple[object, ...]] = []
        for name, results in answers.items():
            setattr(self, name, self._function(name, results))

    def _function(self, name: str, results: list[object]) -> _Call:
        def call(*args: object) -> object:
            self.calls.append((name, *args))
            if name == "QueryInformationJobObject" and isinstance(args[2], ctypes._Pointer):
                listed = args[2].contents
                pids = results[0]
                assert isinstance(pids, list)
                listed.listed = len(pids)
                for index, pid in enumerate(pids):
                    listed.ids[index] = pid
                return 1
            answer = results.pop(0) if len(results) > 1 else results[0]
            if isinstance(answer, BaseException):
                raise answer
            if name == "IsProcessInJob" and isinstance(args[2], ctypes._Pointer):
                if answer is None:
                    return 0
                args[2].contents.value = answer
                return 1
            return answer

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
        "QueryInformationJobObject": [[]],
        "IsProcessInJob": [1],
        "WaitForSingleObject": [0],
        "CloseHandle": [1],
        "GetLastError": [5],
        "OpenThread": [77],
        "GetCurrentThreadId": [4242],
        "CancelSynchronousIo": [1],
        "PeekNamedPipe": [1],
    }
    return FakeLibrary(defaults | answers)


def test_a_program_is_put_into_a_job_that_ends_its_processes_with_pyscribe() -> None:
    kernel32, ntdll = _kernel32(), FakeLibrary({"NtResumeProcess": [0]})

    job = Win32Jobs(kernel32, ntdll).start(4242)

    assert job == JOB
    assert kernel32.named("CreateJobObjectW") == [(None, None)]
    assert kernel32.named("OpenProcess") == [(0x0B01, 0, 4242)]
    assert kernel32.named("AssignProcessToJobObject") == [(JOB, PROCESS)]
    assert ntdll.named("NtResumeProcess") == [(PROCESS,)]
    assert kernel32.named("CloseHandle") == [(PROCESS,)]
    [(job_set, kind, limits, size)] = kernel32.named("SetInformationJobObject")
    assert job_set == JOB
    assert (kind, size) == (9, 144)
    assert isinstance(limits, ctypes._Pointer)
    assert limits.contents.basic.flags == 0x2000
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


def test_a_process_that_does_not_resume_is_refused_and_its_handles_closed() -> None:
    kernel32 = _kernel32()

    with pytest.raises(OSError, match="could not start"):
        Win32Jobs(kernel32, FakeLibrary({"NtResumeProcess": [0xC0000005]})).start(4242)

    assert kernel32.named("CloseHandle") == [(PROCESS,), (JOB,)]


@pytest.mark.parametrize(
    ("failing", "closed"),
    [
        ({"CreateJobObjectW": [None]}, []),
        ({"SetInformationJobObject": [0]}, [(JOB,)]),
        ({"OpenProcess": [None]}, [(JOB,)]),
        ({"AssignProcessToJobObject": [0]}, [(PROCESS,), (JOB,)]),
    ],
)
def test_a_job_that_could_not_be_set_up_is_closed(
    failing: dict[str, list[object]], closed: list[tuple[object, ...]]
) -> None:
    kernel32 = _kernel32(**failing)

    with pytest.raises(OSError, match="Windows could not"):
        Win32Jobs(kernel32, FakeLibrary({"NtResumeProcess": [0]})).start(4242)

    assert kernel32.named("CloseHandle") == closed


def test_ending_a_job_waits_until_each_of_its_processes_is_gone() -> None:
    """A process is gone once Windows closed its handles; the job counts it gone a moment before."""
    kernel32 = _kernel32(QueryInformationJobObject=[[11, 12]], OpenProcess=[111, 112])

    Win32Jobs(kernel32, FakeLibrary({})).end(JOB)

    assert [call[0] for call in kernel32.calls] == [
        "QueryInformationJobObject",
        "OpenProcess",
        "IsProcessInJob",
        "OpenProcess",
        "IsProcessInJob",
        "TerminateJobObject",  # held before it ends them, so no other process gets their ids
        "CloseHandle",
        "WaitForSingleObject",
        "CloseHandle",
        "WaitForSingleObject",
        "CloseHandle",
    ]
    [(job, kind, _, size, rest)] = kernel32.named("QueryInformationJobObject")
    assert (job, kind, size, rest) == (JOB, 3, 8 + 256 * ctypes.sizeof(ctypes.c_size_t), None)
    assert kernel32.named("OpenProcess") == [(0x00101000, 0, 11), (0x00101000, 0, 12)]
    assert [call[:2] for call in kernel32.named("IsProcessInJob")] == [(111, JOB), (112, JOB)]
    assert [handle for handle, _ in kernel32.named("WaitForSingleObject")] == [111, 112]
    assert kernel32.named("CloseHandle") == [(JOB,), (111,), (112,)]


def test_an_id_windows_gave_to_a_process_outside_the_job_is_not_waited_for() -> None:
    kernel32 = _kernel32(
        QueryInformationJobObject=[[11, 12]], OpenProcess=[111, 112], IsProcessInJob=[0, 1]
    )

    Win32Jobs(kernel32, FakeLibrary({})).end(JOB)

    assert [handle for handle, _ in kernel32.named("WaitForSingleObject")] == [112]
    assert kernel32.named("CloseHandle") == [(111,), (JOB,), (112,)]


def test_a_process_windows_cannot_tell_to_be_in_the_job_is_waited_for() -> None:
    kernel32 = _kernel32(QueryInformationJobObject=[[11]], OpenProcess=[111], IsProcessInJob=[None])

    Win32Jobs(kernel32, FakeLibrary({})).end(JOB)

    assert [handle for handle, _ in kernel32.named("WaitForSingleObject")] == [111]


def test_a_job_windows_does_not_terminate_is_closed_before_the_wait_which_ends_it() -> None:
    kernel32 = _kernel32(
        QueryInformationJobObject=[[11]], OpenProcess=[111], TerminateJobObject=[0]
    )

    Win32Jobs(kernel32, FakeLibrary({})).end(JOB)

    names = [call[0] for call in kernel32.calls]
    assert names.index("CloseHandle") < names.index("WaitForSingleObject")
    assert kernel32.named("CloseHandle")[0] == (JOB,)


def test_a_process_gone_before_it_is_held_is_not_waited_for() -> None:
    kernel32 = _kernel32(QueryInformationJobObject=[[11, 12]], OpenProcess=[None, 112])

    Win32Jobs(kernel32, FakeLibrary({})).end(JOB)

    assert [call[0] for call in kernel32.named("IsProcessInJob")] == [112]
    assert [handle for handle, _ in kernel32.named("WaitForSingleObject")] == [112]
    assert kernel32.named("CloseHandle") == [(JOB,), (112,)]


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
    assert kernel32.OpenThread.restype is ctypes.c_void_p
    assert kernel32.GetCurrentThreadId.restype is ctypes.c_uint32
    handle, number, word = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    assert {name: getattr(kernel32, name).argtypes for name in _TAKING} == {
        "SetInformationJobObject": (handle, number, handle, word),
        "AssignProcessToJobObject": (handle, handle),
        "TerminateJobObject": (handle, word),
        "QueryInformationJobObject": (handle, number, handle, word, handle),
        "IsProcessInJob": (handle, handle, ctypes.POINTER(number)),
        "WaitForSingleObject": (handle, word),
        "CloseHandle": (handle,),
        "OpenThread": (word, number, word),
        "CancelSynchronousIo": (handle,),
        "PeekNamedPipe": (handle, handle, word, handle, handle, handle),
    }
    assert loaded["ntdll"].NtResumeProcess.argtypes == (handle,)
    assert jobs.start(4242) == JOB


def test_posix_ends_the_whole_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))

    kill_group(4242)

    assert killed == [(-4242, 9)]


@pytest.mark.parametrize(
    "answer", [ProcessLookupError, PermissionError], ids=["gone", "macOS: ended, not yet reaped"]
)
def test_posix_ignores_a_group_that_has_ended(
    monkeypatch: pytest.MonkeyPatch, answer: type[OSError]
) -> None:
    def refuse(_pid: int, _sig: int) -> None:
        raise answer

    monkeypatch.setattr(os, "kill", refuse)

    kill_group(4242)


def test_a_job_whose_processes_do_not_end_is_waited_for_no_longer_than_its_wait() -> None:
    kernel32 = _kernel32(
        QueryInformationJobObject=[[11]], OpenProcess=[111], WaitForSingleObject=[258]
    )

    Win32Jobs(kernel32, FakeLibrary({}), reap_s=30.0, clock=FakeClock().now).end(JOB)

    [(handle, waited_ms)] = kernel32.named("WaitForSingleObject")
    assert handle == 111
    assert int(str(waited_ms)) == 30_000
    assert kernel32.named("CloseHandle") == [(JOB,), (111,)]


def test_posix_holds_a_program_by_the_session_it_leads(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))
    groups = ProcessGroups()

    group = groups.start(4242)
    groups.end(group)

    assert (groups.new_session, groups.creation_flags) == (True, 0)
    assert killed == [(-4242, 9)]


def test_a_job_whose_setup_breaks_in_another_way_is_closed_too() -> None:
    refused = ctypes.ArgumentError("argument 2: OverflowError: int too long to convert")
    kernel32 = _kernel32(AssignProcessToJobObject=[refused])

    with pytest.raises(ctypes.ArgumentError):
        Win32Jobs(kernel32, FakeLibrary({"NtResumeProcess": [0]})).start(4242)

    assert kernel32.named("CloseHandle") == [(PROCESS,), (JOB,)]


def test_each_system_stops_a_read_of_the_output_its_own_way() -> None:
    assert isinstance(ProcessGroups().stopper(), PollingStopper)
    assert isinstance(Win32Jobs(_kernel32(), FakeLibrary({})).stopper(), CancellingStopper)
