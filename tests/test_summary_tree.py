import gc
import sys
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, override

import pytest
from fakes import FakeJobs, LeavesBehind, UnreadableJobs
from hang_guards import (
    WAIT_S,
    Watched,
    joined,
    threads_end,
    wait_released,
    watched_once_written,
)

from pyscribe.summary.pipes import PollingStopper, Stopper
from pyscribe.summary.process_tree import (
    Done,
    OutputTooLongError,
    OutputUnfinishedError,
    Tree,
)
from pyscribe.summary.prompt import SummaryError
from pyscribe.summary.runner import SYSTEM_JOBS, Runner

FAKE = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]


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
    assert jobs.ended == jobs.started


def test_error_output_past_the_limit_is_refused_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "crash")

    with pytest.raises(OutputTooLongError):
        _tree(FakeJobs(), tmp_path).finish(b"", timeout_s=WAIT_S, limit=5)


@dataclass
class _HeldJobs(FakeJobs):
    ending: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    @override
    def end(self, job: int) -> None:
        self.ending.set()
        wait_released(self.release, "the test never let the job end")
        super().end(job)


def test_ending_a_program_again_returns_only_once_its_processes_are_gone(tmp_path: Path) -> None:
    jobs = _HeldJobs()
    tree = _tree(jobs, tmp_path)
    first = threading.Thread(
        target=tree.finish, args=(b"",), kwargs={"timeout_s": WAIT_S, "limit": 1 << 20}
    )
    first.start()
    assert jobs.ending.wait(WAIT_S)
    ended_when_it_returned: list[list[int]] = []
    again = threading.Event()

    def end_again() -> None:
        again.set()
        tree.end()
        ended_when_it_returned.append(list(jobs.ended))

    second = threading.Thread(target=end_again)
    second.start()
    assert again.wait(WAIT_S)
    jobs.release.set()
    joined(first)
    joined(second)
    assert ended_when_it_returned == [jobs.started]
    assert jobs.ended == jobs.started


def test_a_program_that_ends_without_reading_its_input_is_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_DEAF", "1")

    with threads_end():
        done = _tree(FakeJobs(), tmp_path).finish(b"x" * (8 << 20), timeout_s=WAIT_S, limit=1 << 20)

    assert done == Done(0, b"", b"")


@dataclass
class _BrokenJobs(FakeJobs):
    watched: list[Watched] = field(default_factory=list[Watched])

    @override
    def start(self, pid: int) -> int:
        self.watched.append(Watched(pid))
        msg = "the job API broke"
        raise RuntimeError(msg)


def test_a_program_whose_job_breaks_in_another_way_is_not_left_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "hang")
    monkeypatch.setenv("FAKE_CLI_STARTED", str(tmp_path / "started"))
    jobs = _BrokenJobs()

    with pytest.raises(RuntimeError, match="the job API broke"):
        _tree(jobs, tmp_path)

    [program] = jobs.watched
    assert program.ends()


class _SystemJobsSeen:
    """The system's own jobs, which end processes for real, noting what they were given."""

    def __init__(self) -> None:
        self.creation_flags = SYSTEM_JOBS.creation_flags
        self.new_session = SYSTEM_JOBS.new_session
        self.output_wait_s = SYSTEM_JOBS.output_wait_s
        self.watched: list[Watched] = []
        self.ended: list[int] = []

    def start(self, pid: int) -> int:
        self.watched.append(Watched(pid))
        return SYSTEM_JOBS.start(pid)

    def end(self, job: int) -> None:
        self.ended.append(job)
        SYSTEM_JOBS.end(job)

    def stopper(self) -> Stopper:
        return SYSTEM_JOBS.stopper()


@contextmanager
def _third_thread_refused(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[threading.Thread]]:
    real_start = threading.Thread.start
    started: list[threading.Thread] = []

    def refuse_the_third(thread: threading.Thread) -> None:
        started.append(thread)
        if len(started) == 3:
            msg = "can't start new thread"
            raise RuntimeError(msg)
        real_start(thread)

    with monkeypatch.context() as threads:
        threads.setattr(threading.Thread, "start", refuse_the_third)
        yield started


def test_a_program_whose_input_cannot_be_fed_is_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = _SystemJobsSeen()
    tree = Tree(FAKE, cwd=str(tmp_path), env=None, jobs=jobs)

    with _third_thread_refused(monkeypatch), pytest.raises(RuntimeError, match="can't start"):
        tree.finish(b"", timeout_s=WAIT_S, limit=1 << 20)

    assert len(jobs.ended) == 1
    [program] = jobs.watched
    assert program.ends()


@dataclass
class _UnendingJobs(FakeJobs):
    """Ends the program, not the process it left holding its output."""

    left_pid: Path = Path()
    watched: list[Watched] = field(default_factory=list[Watched])

    @override
    def start(self, pid: int) -> int:
        self.watched.append(Watched(pid))
        return pid

    @override
    def end(self, job: int) -> None:
        self.watched.append(watched_once_written(self.left_pid))
        self.watched[0].end()
        msg = "the job could not be ended"
        raise RuntimeError(msg)


def test_readers_are_stopped_even_when_the_job_cannot_be_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "hang")
    monkeypatch.setenv("FAKE_CLI_STARTED", str(tmp_path / "started"))
    monkeypatch.setenv("FAKE_CLI_LEAVE", "holding")
    monkeypatch.setenv("FAKE_CLI_LEAVE_PID", str(tmp_path / "left.pid"))
    jobs = _UnendingJobs(left_pid=tmp_path / "left.pid")
    tree = Tree(FAKE, cwd=str(tmp_path), env=None, jobs=jobs)

    try:
        with (
            _third_thread_refused(monkeypatch) as started,
            pytest.raises(RuntimeError, match="the job could not be ended"),
        ):
            tree.finish(b"", timeout_s=WAIT_S, limit=1 << 20)
        reading = [thread.name for thread in started[:2] if thread.is_alive()]
    finally:
        [program, left] = jobs.watched
        left.end()
        assert program.ends()
        assert left.ends()

    assert reading == []


def test_a_program_whose_output_cannot_be_read_is_ended_and_leaves_no_pipe_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs = _SystemJobsSeen()
    tree = Tree(FAKE, cwd=str(tmp_path), env=None, jobs=jobs)

    def refuse(_thread: threading.Thread) -> None:
        msg = "can't start new thread"
        raise RuntimeError(msg)

    with monkeypatch.context() as threads:
        threads.setattr(threading.Thread, "start", refuse)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            tree.finish(b"", timeout_s=WAIT_S, limit=1 << 20)
    with warnings.catch_warnings(record=True) as left:
        warnings.simplefilter("always")
        del tree
        gc.collect()

    assert [str(w.message) for w in left if issubclass(w.category, ResourceWarning)] == []
    [program] = jobs.watched
    assert program.ends()


@pytest.mark.parametrize("held", ["holding", "holding-answer"])
def test_output_a_process_outside_the_job_holds_open_is_read_whole_and_no_further(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, held: str
) -> None:
    whole = _tree(FakeJobs(), tmp_path).finish(b"", timeout_s=WAIT_S, limit=1 << 20)
    pid_file = tmp_path / "left.pid"
    monkeypatch.setenv("FAKE_CLI_LEAVE", held)
    monkeypatch.setenv("FAKE_CLI_LEAVE_PID", str(pid_file))
    jobs = FakeJobs()  # ends nothing, as a job a process escaped from
    left = LeavesBehind(pid_file)

    try:
        with threads_end():
            done = _tree(jobs, tmp_path).finish(b"", timeout_s=WAIT_S, limit=1 << 20, wait=left)
    finally:
        left.watched().end()
        assert left.watched().ends()

    assert whole.stdout
    assert done == whole


def test_input_a_process_outside_the_job_holds_open_is_written_no_further(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pid_file = tmp_path / "left.pid"
    monkeypatch.setenv("FAKE_CLI_DEAF", "1")
    monkeypatch.setenv("FAKE_CLI_LEAVE", "detached")
    monkeypatch.setenv("FAKE_CLI_LEAVE_PID", str(pid_file))
    left = LeavesBehind(pid_file)
    more_than_a_pipe_holds = b"x" * (1 << 20)

    try:
        with threads_end():
            done = _tree(FakeJobs(), tmp_path).finish(
                more_than_a_pipe_holds, timeout_s=WAIT_S, limit=1 << 20, wait=left
            )
    finally:
        left.watched().end()
        assert left.watched().ends()

    assert (done.returncode, done.stdout) == (0, b"")


class _FailsAfterAPart(PollingStopper):
    @override
    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]:
        yield b"# Plan"
        msg = "the pipe broke"
        raise OSError(msg)


class _FailingJobs(FakeJobs):
    @override
    def stopper(self) -> Stopper:
        return _FailsAfterAPart()


def test_a_part_of_the_output_is_not_taken_for_all_of_it_when_reading_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failed: list[str] = []
    monkeypatch.setattr(threading, "excepthook", lambda hook: failed.append(str(hook.exc_value)))

    with threads_end(), pytest.raises(OutputUnfinishedError):
        _tree(_FailingJobs(), tmp_path).finish(b"", timeout_s=WAIT_S, limit=1 << 20)

    assert failed == ["the pipe broke"] * 2


@pytest.mark.parametrize("unread", [0, 1], ids=["the answer", "the errors"])
def test_output_not_read_to_its_end_is_refused_not_taken_as_the_whole_answer(
    tmp_path: Path, unread: int
) -> None:
    jobs = UnreadableJobs(unread=unread)

    with threads_end():
        try:
            with pytest.raises(OutputUnfinishedError):
                _tree(jobs, tmp_path).finish(b"", timeout_s=WAIT_S, limit=1 << 20)
        finally:
            jobs.readers_may_end.set()
