import gc
import multiprocessing as mp
import os
from multiprocessing.context import SpawnContext, SpawnProcess
from multiprocessing.synchronize import SemLock
from typing import ClassVar, override

import pytest
from engine_targets import app_running_a_hanging_job, explain, linger
from hang_guards import WAIT_S, process_ends, received, wait_until
from jobs_harness import events_until_finished

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine import process
from pyscribe.engine.api import Done, EngineRequest, Failed, Progress, Recognized
from pyscribe.engine.process import KILL_TIMEOUT_S, EngineJob

REQUEST = EngineRequest(
    tracks=("a.flac", "b.flac"),
    options=TranscriptionOptions(),
)


def test_successful_job_reports_progress_then_transcript() -> None:
    events = events_until_finished(EngineJob(REQUEST, "engine_targets:echo"))

    assert events[0] == Progress("Working", 0.5, 0.25)
    assert events[1] == Recognized((Word(start=0.0, end=1.0, text="Hallo"),))
    assert isinstance(events[-1], Done)
    assert [u.speaker for u in events[-1].transcript.utterances] == ["Speaker 1", "Speaker 2"]


def test_exception_in_child_becomes_failed_event() -> None:
    events = events_until_finished(EngineJob(REQUEST, "engine_targets:boom"))

    assert events == [Failed("RuntimeError: Grafikkarte überhitzt")]


def test_an_error_meant_for_the_user_is_reported_without_its_class_name() -> None:
    events = events_until_finished(EngineJob(REQUEST, f"engine_targets:{explain.__name__}"))

    assert events == [Failed("Choose another device in the settings.")]


def test_child_crash_without_event_is_reported() -> None:
    events = events_until_finished(EngineJob(REQUEST, "engine_targets:die"))

    assert len(events) == 1
    assert isinstance(events[0], Failed)
    assert "exit code 3" in events[0].error


@pytest.mark.timeout(60)
def test_cancel_kills_a_hanging_job() -> None:
    job = EngineJob(REQUEST, "engine_targets:hang")
    assert job.poll(timeout=WAIT_S) == Progress("Hanging", 0.1)

    job.cancel()

    assert job.finished
    assert not job._process.is_alive()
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
        app.join(WAIT_S)
        assert not app.is_alive()

    assert process_ends(engine_pid)  # otherwise it would hold the GPU until it finished


def test_an_engine_that_hangs_after_its_last_event_is_ended() -> None:
    job = EngineJob(REQUEST, f"engine_targets:{linger.__name__}", kill_timeout_s=0)

    events = events_until_finished(job)

    assert isinstance(events[-1], Done)
    # it would keep the GPU memory and block the next job
    wait_until(lambda: not job._process.is_alive())


def test_a_finished_job_can_be_cancelled_without_effect() -> None:
    job = EngineJob(REQUEST, "engine_targets:echo")
    events_until_finished(job)

    job.cancel()

    assert job.finished
    assert job.poll(timeout=0) is None


class _StubbornProcess(SpawnProcess):
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.calls: list[tuple[str, float | None]] = []
        self._alive = True

    @override
    def start(self) -> None:
        return None

    @override
    def is_alive(self) -> bool:
        return self._alive

    @override
    def terminate(self) -> None:
        self.calls.append(("terminate", None))

    @override
    def kill(self) -> None:
        self.calls.append(("kill", None))
        self._alive = False

    @override
    def join(self, timeout: float | None = None) -> None:
        self.calls.append(("join", timeout))


class _StubbornContext(SpawnContext):
    Process: ClassVar[type[SpawnProcess]] = _StubbornProcess


def test_cancel_kills_a_process_that_survives_terminate() -> None:
    job = EngineJob(REQUEST, "engine_targets:hang", context=_StubbornContext())

    job.cancel()

    stubborn = job._process
    assert isinstance(stubborn, _StubbornProcess)
    assert stubborn.calls == [
        ("terminate", None),
        ("join", KILL_TIMEOUT_S),
        ("kill", None),
        ("join", KILL_TIMEOUT_S),
        ("join", KILL_TIMEOUT_S),
    ]
    assert job.finished


def test_cancel_waits_for_the_process_as_long_as_the_job_was_told() -> None:
    job = EngineJob(REQUEST, "engine_targets:hang", 3 * WAIT_S, context=_StubbornContext())

    job.cancel()

    stubborn = job._process
    assert isinstance(stubborn, _StubbornProcess)
    assert {timeout for name, timeout in stubborn.calls if name == "join"} == {3 * WAIT_S}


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


def test_an_engine_job_leaves_nothing_to_python_s_garbage_collector() -> None:
    before = _semaphores()
    job = EngineJob(REQUEST, "engine_targets:echo")

    events = events_until_finished(job)

    assert isinstance(events[-1], Done)
    assert _semaphores() <= before
