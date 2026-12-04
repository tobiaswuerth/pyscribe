import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Failed, Progress
from pyscribe.jobs import remote
from pyscribe.jobs.remote import RemoteError, RemoteJob, RemoteRunner

URL = "http://worker.example"
JOB_URL = f"{URL}/v1/jobs/run-1"
Handler = Callable[[httpx2.Request], httpx2.Response]


class _Wire:
    """A client whose requests go to `handler` and are remembered."""

    def __init__(self, handler: Handler) -> None:
        self.requests: list[httpx2.Request] = []

        def record(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            return handler(request)

        self.client = httpx2.Client(transport=httpx2.MockTransport(record))

    @property
    def sent(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.requests]


def _status(
    state: JobState, stage: str = "", progress: float = 0.0, error: str | None = None
) -> httpx2.Response:
    status = JobStatus(state=state, stage=stage, progress=progress, error=error)
    return httpx2.Response(200, content=status.model_dump_json())


def _unreachable(request: httpx2.Request) -> httpx2.Response:
    msg = "connection refused"
    raise httpx2.ConnectError(msg, request=request)


@pytest.fixture(autouse=True)
def _check_every_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "STATUS_EVERY_S", 0.0)


def test_the_runner_is_called_remote() -> None:
    assert RemoteRunner(URL, "token").name == "remote"


@pytest.mark.parametrize(
    ("status", "event"),
    [
        (_status(JobState.QUEUED), Progress("Waiting on the remote worker", 0.0)),
        (
            _status(JobState.RUNNING, stage="Transcribing Mic", progress=0.4),
            Progress("Transcribing Mic (remote)", 0.4),
        ),
    ],
)
def test_a_job_that_is_not_finished_reports_its_progress(
    status: httpx2.Response, event: Progress
) -> None:
    wire = _Wire(lambda _request: status)
    job = RemoteJob(wire.client, JOB_URL)

    reported = job.poll(0.0)

    assert reported == event
    assert not job.finished
    assert wire.sent == ["GET /v1/jobs/run-1"]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (_status(JobState.FAILED, error="out of memory"), "Remote worker: out of memory"),
        (_status(JobState.CANCELLED), "The job was cancelled on the remote worker."),
    ],
)
def test_a_job_that_ended_without_a_transcript_is_failed_and_deleted_on_the_worker(
    status: httpx2.Response, message: str
) -> None:
    wire = _Wire(lambda request: status if request.method == "GET" else httpx2.Response(204))
    job = RemoteJob(wire.client, JOB_URL)

    assert job.poll(0.0) == Failed(message)

    assert job.finished
    assert wire.sent == ["GET /v1/jobs/run-1", "DELETE /v1/jobs/run-1"]
    assert wire.client.is_closed


def test_a_finished_job_is_not_asked_again() -> None:
    wire = _Wire(lambda _request: _status(JobState.CANCELLED))
    job = RemoteJob(wire.client, JOB_URL)
    job.poll(0.0)
    asked = len(wire.requests)

    assert job.poll(0.0) is None
    job.cancel()

    assert len(wire.requests) == asked


def test_cancelling_asks_the_worker_to_stop_and_then_deletes_the_job() -> None:
    wire = _Wire(lambda _request: httpx2.Response(202))
    job = RemoteJob(wire.client, JOB_URL)

    job.cancel()

    assert job.finished
    assert wire.sent == ["POST /v1/jobs/run-1/cancel", "DELETE /v1/jobs/run-1"]
    assert wire.client.is_closed


@pytest.mark.parametrize(
    "handler",
    [_unreachable, lambda _request: httpx2.Response(401)],
    ids=["unreachable", "token rejected"],
)
def test_a_cancel_the_worker_does_not_get_is_logged_and_the_job_still_ends(
    handler: Handler, caplog: pytest.LogCaptureFixture
) -> None:
    wire = _Wire(handler)
    job = RemoteJob(wire.client, JOB_URL)

    with caplog.at_level(logging.ERROR):
        job.cancel()

    assert any(f"Cancelling the remote job {JOB_URL} failed" in r.message for r in caplog.records)
    assert job.finished
    assert wire.client.is_closed


def test_a_job_that_cannot_be_deleted_on_the_worker_is_logged_and_still_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return _unreachable(request)
        return _status(JobState.FAILED, error="x")

    wire = _Wire(handler)
    job = RemoteJob(wire.client, JOB_URL)

    with caplog.at_level(logging.ERROR):
        assert job.poll(0.0) == Failed("Remote worker: x")

    assert any(f"Could not delete the finished job {JOB_URL}" in r.message for r in caplog.records)
    assert job.finished
    assert wire.client.is_closed


def test_a_worker_that_stays_unreachable_fails_the_job_without_deleting_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(remote, "OUTAGE_LIMIT_S", 0.0)
    wire = _Wire(_unreachable)
    job = RemoteJob(wire.client, JOB_URL)

    assert job.poll(0.0) == Failed("Lost the remote worker for 0 s: connection refused")

    assert job.finished
    assert wire.sent == ["GET /v1/jobs/run-1"]
    assert wire.client.is_closed


def test_a_short_outage_is_waited_out_and_forgotten_once_the_worker_answers() -> None:
    answers: list[Handler] = [_unreachable, lambda _request: _status(JobState.QUEUED)]

    def handler(request: httpx2.Request) -> httpx2.Response:
        return answers.pop(0)(request)

    wire = _Wire(handler)
    job = RemoteJob(wire.client, JOB_URL)

    assert job.poll(0.0) is None
    assert job.poll(0.0) == Progress("Waiting on the remote worker", 0.0)

    assert not job.finished


@pytest.fixture
def run(tmp_path: Path) -> tuple[Path, RunInfo]:
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="m", sample_rate=1
    )
    (tmp_path / track.file).write_bytes(b"audio")
    created = datetime(2026, 11, 26, 12, tzinfo=UTC)
    info = RunInfo(
        id="2026-11-26_12-00-00",
        created=created,
        duration_s=1,
        state=RecordingState.COMPLETE,
        tracks=(track,),
    )
    return tmp_path, info


@pytest.mark.parametrize(
    "handler",
    [_unreachable, lambda _request: httpx2.Response(201, content=b"<html>proxy</html>")],
    ids=["unreachable", "not the worker"],
)
def test_a_worker_that_cannot_take_the_job_is_reported_and_the_client_closed(
    handler: Handler, run: tuple[Path, RunInfo]
) -> None:
    wire = _Wire(handler)
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client)

    with pytest.raises(RemoteError, match=rf"Cannot reach the remote worker at {URL}/v1: "):
        runner.start(*run, TranscriptionOptions())

    assert wire.client.is_closed
    assert wire.requests[0].headers["authorization"] == "Bearer fixture-token"
