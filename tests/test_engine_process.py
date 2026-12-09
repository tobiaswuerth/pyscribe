import multiprocessing as mp
import os
import signal
import sys
import time
from multiprocessing.context import SpawnContext, SpawnProcess
from typing import ClassVar, override

import pytest
from engine_targets import app_running_a_hanging_job, explain, linger
from fakes import WAIT_S

from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine import process
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Failed, Progress
from pyscribe.engine.process import KILL_TIMEOUT_S, EngineJob

REQUEST = EngineRequest(
    tracks=("a.flac", "b.flac"),
    options=TranscriptionOptions(),
)


def _events(job: EngineJob, deadline_s: float = WAIT_S) -> list[EngineEvent]:
    events: list[EngineEvent] = []
    end = time.monotonic() + deadline_s
    while not job.finished and time.monotonic() < end:
        event = job.poll(timeout=0.5)
        if event is not None:
            events.append(event)
    assert job.finished, "engine job did not finish in time"
    return events


def test_successful_job_reports_progress_then_transcript() -> None:
    events = _events(EngineJob(REQUEST, "engine_targets:echo"))

    assert events[0] == Progress("Working", 0.5)
    assert isinstance(events[-1], Done)
    assert [u.speaker for u in events[-1].transcript.utterances] == ["Speaker 1", "Speaker 2"]


def test_exception_in_child_becomes_failed_event() -> None:
    events = _events(EngineJob(REQUEST, "engine_targets:boom"))

    assert events == [Failed("RuntimeError: Grafikkarte überhitzt")]


def test_an_error_meant_for_the_user_is_reported_without_its_class_name() -> None:
    events = _events(EngineJob(REQUEST, f"engine_targets:{explain.__name__}"))

    assert events == [Failed("Choose another device in the settings.")]


def test_child_crash_without_event_is_reported() -> None:
    events = _events(EngineJob(REQUEST, "engine_targets:die"))

    assert len(events) == 1
    assert isinstance(events[0], Failed)
    assert "exit code 3" in events[0].error


@pytest.mark.timeout(60)
def test_cancel_kills_a_hanging_job() -> None:
    job = EngineJob(REQUEST, "engine_targets:hang")
    first = None
    end = time.monotonic() + WAIT_S
    while first is None and time.monotonic() < end:
        first = job.poll(timeout=1.0)
    assert first == Progress("Hanging", 0.1)

    started = time.monotonic()
    job.cancel()

    assert job.finished
    assert time.monotonic() - started < 10
    assert job.poll(timeout=0.1) is None


if sys.platform == "win32":
    import _winapi

    def _exits_within(pid: int, seconds: float) -> bool:
        """Wait for a process to end; kill it if it does not, so a failing test leaves nothing."""
        synchronize, terminate, inherit_handle = 0x00100000, 0x0001, False
        try:
            handle = _winapi.OpenProcess(synchronize | terminate, inherit_handle, pid)
        except OSError:
            return True
        try:
            if _winapi.WaitForSingleObject(handle, round(seconds * 1000)) == _winapi.WAIT_OBJECT_0:
                return True
            _winapi.TerminateProcess(handle, 1)
            return False
        finally:
            _winapi.CloseHandle(handle)

else:

    def _exits_within(pid: int, seconds: float) -> bool:
        """Wait for a process to end; kill it if it does not, so a failing test leaves nothing."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)  # signal 0 only checks that the process exists
            except ProcessLookupError:
                return True
            time.sleep(0.05)
        os.kill(pid, signal.SIGKILL)
        return False


def test_engine_ends_itself_when_the_app_is_killed() -> None:
    context = mp.get_context("spawn")
    engine_pids: mp.Queue[int] = context.Queue()
    app = context.Process(target=app_running_a_hanging_job, args=(engine_pids,))
    app.start()
    try:
        engine_pid = engine_pids.get(timeout=WAIT_S)
    finally:
        app.kill()  # like Task Manager or a crash: the app gets no chance to clean up
        app.join(10)
        assert not app.is_alive()

    assert _exits_within(engine_pid, 5)  # otherwise it would hold the GPU until it finished


def test_an_engine_that_hangs_after_its_last_event_is_killed_after_the_kill_timeout() -> None:
    job = EngineJob(REQUEST, f"engine_targets:{linger.__name__}", kill_timeout_s=0.5)
    pid = job._process.pid or 0
    events: list[EngineEvent] = []
    longest_poll = 0.0

    end = time.monotonic() + WAIT_S
    while time.monotonic() < end:
        began = time.monotonic()
        if (event := job.poll(timeout=0.5)) is not None:
            events.append(event)
        longest_poll = max(longest_poll, time.monotonic() - began)
        if job.finished:
            break

    assert isinstance(events[-1], Done)
    assert longest_poll < 3  # the default timeout would take 5 s, twice
    assert not job._process.is_alive()  # it would keep the GPU memory and block the next job
    assert _exits_within(pid, 5)


def test_a_finished_job_can_be_cancelled_without_effect() -> None:
    job = EngineJob(REQUEST, "engine_targets:echo")
    _events(job)

    job.cancel()

    assert job.finished
    assert job.poll(timeout=0.1) is None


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
