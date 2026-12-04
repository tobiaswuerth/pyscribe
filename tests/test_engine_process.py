import multiprocessing as mp
import os
import signal
import sys
import time

import pytest
from engine_targets import app_running_a_hanging_job

from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Failed, Progress
from pyscribe.engine.process import EngineJob

REQUEST = EngineRequest(
    tracks=("a.flac", "b.flac"),
    options=TranscriptionOptions(),
)


def _events(job: EngineJob, deadline_s: float = 60.0) -> list[EngineEvent]:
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


def test_child_crash_without_event_is_reported() -> None:
    events = _events(EngineJob(REQUEST, "engine_targets:die"))

    assert len(events) == 1
    assert isinstance(events[0], Failed)
    assert "exit code 3" in events[0].error


@pytest.mark.timeout(60)
def test_cancel_kills_a_hanging_job() -> None:
    job = EngineJob(REQUEST, "engine_targets:hang")
    first = None
    while first is None:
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
            return True  # already gone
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
        engine_pid = engine_pids.get(timeout=60)
    finally:
        app.kill()  # like Task Manager or a crash: the app gets no chance to clean up
        app.join(10)

    assert _exits_within(engine_pid, 5)  # otherwise it would hold the GPU until it finished
