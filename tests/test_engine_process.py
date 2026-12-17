import gc
import multiprocessing as mp
import os
import threading
from collections.abc import Callable, Iterator
from multiprocessing.synchronize import SemLock
from typing import Never, override

import pytest
from engine_fakes import EndingProcess, Ends, StubbornProcess, TimedPipe
from engine_targets import app_running_a_hanging_job, explain, fail_and_linger, served
from fakes import at_line
from hang_guards import (
    WAIT_S,
    guarded,
    joined,
    process_ends,
    received,
    started_pid,
    threads_end,
    wait_released,
    wait_until,
)
from jobs_harness import events_until_finished

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine import process
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Failed, Progress, Recognized
from pyscribe.engine.process import KILL_TIMEOUT_S, EngineHost

REQUEST = EngineRequest(
    tracks=("a.flac", "b.flac"),
    options=TranscriptionOptions(),
)
Hosts = Callable[[str], EngineHost]


@pytest.fixture
def hosts() -> Iterator[Hosts]:
    started: list[EngineHost] = []

    def host(target: str) -> EngineHost:
        started.append(EngineHost(f"engine_targets:{target}"))
        return started[-1]

    yield host
    for engine in started:
        engine.close()


def _job(track: str) -> EngineRequest:
    return EngineRequest(tracks=(track,), options=TranscriptionOptions())


def _said(events: list[EngineEvent]) -> str:
    done = events[-1]
    assert isinstance(done, Done)
    return done.transcript.utterances[0].text


def test_successful_job_reports_progress_then_transcript(hosts: Hosts) -> None:
    events = events_until_finished(hosts("echo").start(REQUEST))

    assert events[0] == Progress("Working", 0.5, 0.25)
    assert events[1] == Recognized((Word(start=0.0, end=1.0, text="Hallo"),))
    assert isinstance(events[-1], Done)
    assert [u.speaker for u in events[-1].transcript.utterances] == ["Speaker 1", "Speaker 2"]


def test_the_next_job_runs_in_the_engine_the_last_one_left(hosts: Hosts) -> None:
    host = hosts(served.__name__)

    said = [_said(events_until_finished(host.start(_job("a.flac")))) for _ in range(3)]

    assert said == ["job 1", "job 2", "job 3"]


@pytest.mark.parametrize("ending", ["fail.flac", "crash", "abort"])
def test_a_job_that_fails_crashes_or_is_aborted_leaves_the_next_a_new_engine(
    hosts: Hosts, ending: str
) -> None:
    host = hosts(served.__name__)
    events_until_finished(host.start(_job("a.flac")))
    if ending == "abort":
        job = host.start(_job("hang.flac"))
        assert job.poll(WAIT_S) == Progress("Hanging", 0.1)
        job.cancel()
    elif ending == "crash":
        job = host.start(_job("hang.flac"))
        assert job.poll(WAIT_S) == Progress("Hanging", 0.1)
        job._engine.process.kill()
        assert isinstance(events_until_finished(job)[-1], Failed)
    else:
        assert events_until_finished(host.start(_job(ending))) == [
            Failed("RuntimeError: The model ran out of memory.")
        ]

    assert _said(events_until_finished(host.start(_job("a.flac")))) == "job 1"


def test_an_engine_that_ended_while_idle_is_started_again(hosts: Hosts) -> None:
    host = hosts(served.__name__)
    first = host.start(_job("a.flac"))
    events_until_finished(first)
    first._engine.process.kill()
    joined(first._engine.process)

    assert _said(events_until_finished(host.start(_job("a.flac")))) == "job 1"


def test_the_engine_takes_one_job_at_a_time(hosts: Hosts) -> None:
    host = hosts(served.__name__)
    running = host.start(_job("hang.flac"))

    with pytest.raises(RuntimeError, match="one job at a time"):
        host.start(_job("a.flac"))
    running.cancel()
    assert _said(events_until_finished(host.start(_job("a.flac")))) == "job 1"


def test_closing_ends_the_engine(hosts: Hosts) -> None:
    host = hosts("echo")
    job = host.start(REQUEST)
    events_until_finished(job)

    host.close()

    assert process_ends(started_pid(job._engine.process))
    assert job._engine.process.exitcode == 0
    assert isinstance(events_until_finished(host.start(REQUEST))[-1], Done)


def test_an_engine_that_would_hang_after_its_failure_is_ended(hosts: Hosts) -> None:
    job = hosts(fail_and_linger.__name__).start(REQUEST)

    events = events_until_finished(job)

    assert isinstance(events[-1], Failed)
    # it would keep its GPU memory
    wait_until(lambda: not job._engine.process.is_alive(), what="the engine process to end")


def test_exception_in_child_becomes_failed_event(hosts: Hosts) -> None:
    events = events_until_finished(hosts("boom").start(REQUEST))

    assert events == [Failed("RuntimeError: Grafikkarte überhitzt")]


def test_a_failure_in_the_engine_brings_its_traceback_for_the_log(hosts: Hosts) -> None:
    [failed] = events_until_finished(hosts("boom").start(REQUEST))

    assert isinstance(failed, Failed)
    assert failed.trace.startswith("Traceback (most recent call last):")
    assert ", in boom\n" in failed.trace
    assert failed.trace.endswith("RuntimeError: Grafikkarte überhitzt\n")


def test_an_error_meant_for_the_user_is_reported_without_its_class_name(hosts: Hosts) -> None:
    events = events_until_finished(hosts(explain.__name__).start(REQUEST))

    assert events == [Failed("Choose another device in the settings.")]


def test_child_crash_without_event_is_reported(hosts: Hosts) -> None:
    events = events_until_finished(hosts("die").start(REQUEST))

    assert len(events) == 1
    assert isinstance(events[0], Failed)
    assert "exit code 3" in events[0].error


@pytest.mark.timeout(60)
def test_cancel_kills_a_hanging_job(hosts: Hosts) -> None:
    job = hosts("hang").start(REQUEST)
    assert job.poll(timeout=WAIT_S) == Progress("Hanging", 0.1)

    job.cancel()

    assert job.finished
    assert not job._engine.process.is_alive()
    assert job.poll(timeout=0) is None


def test_engine_ends_itself_when_the_app_is_killed() -> None:
    context = mp.get_context("spawn")
    answers, engine_pids = context.Pipe(duplex=False)
    app = context.Process(target=app_running_a_hanging_job, args=(engine_pids,))
    app.start()
    try:
        engine_pid: int = received(answers)
    finally:
        app.kill()  # like Task Manager or a crash: the app gets no chance to clean up
        joined(app)

    assert process_ends(engine_pid)  # otherwise it would hold the GPU until it finished


def test_a_finished_job_can_be_cancelled_without_ending_the_engine(hosts: Hosts) -> None:
    job = hosts("echo").start(REQUEST)
    events_until_finished(job)

    job.cancel()

    assert job.finished
    assert job.poll(timeout=0) is None
    assert job._engine.process.is_alive()


def _stubborn_engine() -> tuple[process._Engine, StubbornProcess]:
    stubborn = StubbornProcess()
    return process._Engine(stubborn, Ends(), Ends()), stubborn


def test_an_engine_that_survives_terminate_is_killed() -> None:
    engine, stubborn = _stubborn_engine()

    engine.stop(KILL_TIMEOUT_S)

    assert stubborn.calls == [
        ("terminate", None),
        ("join", KILL_TIMEOUT_S),
        ("kill", None),
        ("join", KILL_TIMEOUT_S),
    ]


def test_an_engine_is_waited_for_as_long_as_it_was_told() -> None:
    engine, stubborn = _stubborn_engine()

    engine.stop(3 * WAIT_S)

    assert {timeout for name, timeout in stubborn.calls if name == "join"} == {3 * WAIT_S}


def test_ending_an_engine_that_does_not_end_on_its_own_kills_it() -> None:
    stubborn, pipe = StubbornProcess(), TimedPipe()

    process._Engine(stubborn, Ends(), pipe, clock=pipe.clock).end(KILL_TIMEOUT_S)

    assert pipe.now == KILL_TIMEOUT_S
    assert stubborn.calls == [
        ("terminate", None),
        ("join", KILL_TIMEOUT_S),
        ("kill", None),
        ("join", KILL_TIMEOUT_S),
    ]


def test_an_engine_that_ends_when_told_is_waited_for_no_longer() -> None:
    ending, pipe = EndingProcess(), TimedPipe(ends_at=1.0)

    guarded(lambda: process._Engine(ending, Ends(), pipe, clock=pipe.clock).end(KILL_TIMEOUT_S))

    assert pipe.now == 1.0
    assert ending.calls == [("join", KILL_TIMEOUT_S)]


class _SlowMessage:
    """One long message: reading it lasts until the test lets it end."""

    def __init__(self) -> None:
        self.reading = threading.Event()
        self.release = threading.Event()

    def poll(self, timeout: float, /) -> bool:
        del timeout
        return not self.release.is_set()

    def recv(self) -> EngineEvent:
        self.reading.set()
        wait_released(self.release, "the test never let the message end")
        return Progress("Working", 0.5)

    def close(self) -> None:
        return None


def test_an_engine_is_not_ended_while_a_message_from_it_is_half_read() -> None:
    stubborn, pipe = StubbornProcess(), _SlowMessage()
    engine = process._Engine(stubborn, Ends(), pipe)
    got: list[EngineEvent | None] = []

    with threads_end():
        reader = threading.Thread(target=lambda: got.append(engine.next_event(WAIT_S)))
        reader.start()
        assert pipe.reading.wait(WAIT_S)
        stopper = threading.Thread(target=engine.stop, args=(KILL_TIMEOUT_S,))
        stopper.start()
        wait_until(
            lambda: at_line(stopper, "_Engine.stop", "self._reading.acquire"),
            what="the end of the engine to wait for the message",
        )
        assert stubborn.calls == []
        pipe.release.set()
        joined(reader)
        joined(stopper)

    assert got == [Progress("Working", 0.5)]
    assert stubborn.calls[0] == ("terminate", None)


class _CutShort:
    def poll(self, timeout: float, /) -> bool:
        del timeout
        return True

    def recv(self) -> Never:
        raise AssertionError  # as multiprocessing does on Windows for a message cut short

    def close(self) -> None:
        return None


def test_a_message_cut_short_by_the_end_of_the_engine_ends_the_wait() -> None:
    ending = EndingProcess()

    assert process._Engine(ending, Ends(), _CutShort()).next_event(WAIT_S) is None
    assert ending.calls == [("join", WAIT_S)]


class _TakenByAnother:
    """A message is there at 1 s, but another thread reads it first; the next comes at `next_s`."""

    def __init__(self, next_s: float) -> None:
        self.now = 0.0
        self._due = [1.0, next_s]
        self._taken = False

    def clock(self) -> float:
        return self.now

    def poll(self, timeout: float, /) -> bool:
        if timeout == 0.0 and not self._taken:
            self._taken = True
            self._due.pop(0)
            return False
        if self._due and self._due[0] <= self.now + timeout:
            self.now = max(self.now, self._due[0])
            return True
        self.now += timeout
        return False

    def recv(self) -> EngineEvent:
        self._due.pop(0)
        return Progress("Working", 0.5)

    def close(self) -> None:
        return None


@pytest.mark.parametrize(
    ("next_s", "got", "waited"), [(3.0, Progress("Working", 0.5), 3.0), (7.0, None, 5.0)]
)
def test_a_message_another_thread_reads_first_leaves_the_rest_of_the_wait(
    next_s: float, got: EngineEvent | None, waited: float
) -> None:
    pipe = _TakenByAnother(next_s)
    engine = process._Engine(StubbornProcess(), Ends(), pipe, clock=pipe.clock)

    assert engine.next_event(5.0) == got
    assert pipe.now == waited


def test_without_a_parent_process_the_engine_watch_does_nothing() -> None:
    process._exit_with_parent()


def test_engine_exits_with_status_1_once_its_parent_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Parent:
        alive = True

        def is_alive(self) -> bool:
            return self.alive

        def join(self, timeout: float) -> None:
            assert timeout > 0
            self.alive = False
            exits.append("parent gone")

    exits: list[str] = []
    monkeypatch.setattr(mp, "parent_process", Parent)
    monkeypatch.setattr(os, "_exit", lambda status: exits.append(f"exit {status}"))

    process._exit_with_parent()

    assert exits == ["parent gone", "exit 1"]


def _semaphores() -> set[int]:
    """Python's garbage collector releases a semaphore, at a moment that can break the tracker."""
    return {id(thing) for thing in gc.get_objects() if isinstance(thing, SemLock)}


def test_an_engine_job_leaves_nothing_to_python_s_garbage_collector(hosts: Hosts) -> None:
    before = _semaphores()
    job = hosts("echo").start(REQUEST)

    events = events_until_finished(job)

    assert isinstance(events[-1], Done)
    assert _semaphores() <= before


def test_closing_during_a_job_leaves_room_for_the_next_one(hosts: Hosts) -> None:
    host = hosts(served.__name__)
    hanging = host.start(_job("hang.flac"))
    assert hanging.poll(WAIT_S) == Progress("Hanging", 0.1)

    host.close()

    assert isinstance(events_until_finished(host.start(_job("a.flac")))[-1], Done)
    assert isinstance(events_until_finished(hanging)[-1], Failed)


class _OneCloseAtATime(Ends):
    """A second close of the handle while the first one runs fails, as Windows does."""

    def __init__(self) -> None:
        self.closing = threading.Event()
        self.release = threading.Event()

    @override
    def close(self) -> None:
        if self.closing.is_set():
            msg = "[WinError 6] The handle is invalid"
            raise OSError(msg)
        self.closing.set()
        wait_released(self.release, "the test never let the close finish")
        self.closing.clear()


def test_an_engine_ended_by_two_threads_at_once_is_ended_once() -> None:
    events = _OneCloseAtATime()
    engine = process._Engine(StubbornProcess(), Ends(), events)
    errors: list[OSError] = []

    def stop() -> None:
        try:
            engine.stop(KILL_TIMEOUT_S)
        except OSError as error:
            errors.append(error)

    with threads_end():
        first, second = (threading.Thread(target=stop) for _ in range(2))
        first.start()
        assert events.closing.wait(WAIT_S)
        second.start()
        wait_until(
            lambda: bool(errors) or at_line(second, "_Engine.stop", "with self._lock"),
            what="a failure or the engine to wait for its lock",
        )
        events.release.set()
        for stopper in (first, second):
            joined(stopper)

    assert errors == []
