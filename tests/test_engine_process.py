import time

import pytest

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
