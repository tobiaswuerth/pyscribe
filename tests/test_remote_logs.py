import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from fake_core import started_manager, stored_run
from hang_guards import threads_end
from jobs_harness import state_of, wait_idle
from remote_harness import FAST, JOB_URL, URL, Handler, Wire, status_answer

from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Progress
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.remote_job import RemoteJob
from pyscribe.jobs.runners import CancelSignal

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
RUNNING = status_answer(JobState.RUNNING, stage="Transcribing", progress=0.5)


def _transcribed_on(
    tmp_path: Path, wire: Callable[[JobManager, str], Wire], caplog: pytest.LogCaptureFixture
) -> tuple[JobState, list[logging.LogRecord]]:
    store, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    client = wire(manager, run_id).client
    runner = RemoteRunner(URL, "fixture-token", client=lambda: client, timing=FAST)
    with caplog.at_level(logging.INFO, "pyscribe"), threads_end():
        try:
            manager.enqueue(run_id, TranscriptionOptions(), runner)
            wait_idle(manager)
        finally:
            manager.shutdown()
    return state_of(manager, run_id), caplog.records


def test_an_upload_aborted_on_its_way_is_one_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def wire(manager: JobManager, run_id: str) -> Wire:
        def aborted_as_the_worker_answers(_request: httpx2.Request) -> httpx2.Response:
            manager.cancel(run_id)
            return httpx2.Response(200, json={"status": "ok"})

        return Wire(lambda _request: httpx2.Response(500), aborted_as_the_worker_answers)

    state, [record] = _transcribed_on(tmp_path, wire, caplog)

    assert state is JobState.CANCELLED
    assert record.levelno == logging.INFO
    assert record.getMessage().endswith(" aborted")
    assert record.exc_info is None


def test_a_transcription_aborted_while_it_runs_is_one_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def wire(manager: JobManager, run_id: str) -> Wire:
        def runs_until_aborted(request: httpx2.Request) -> httpx2.Response:
            if request.method == "POST" and request.url.path.endswith("/jobs"):
                return httpx2.Response(201, json={"id": "run-1"})
            if request.method == "GET":
                manager.cancel(run_id)
                return RUNNING
            return httpx2.Response(202)

        return Wire(runs_until_aborted)

    state, [record] = _transcribed_on(tmp_path, wire, caplog)

    assert state is JobState.CANCELLED
    assert record.getMessage().endswith(" aborted")


def test_an_upload_the_worker_refuses_is_logged_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    refused = httpx2.Response(500, json={"detail": "disk full"})

    state, [record] = _transcribed_on(tmp_path, lambda *_: Wire(lambda _r: refused), caplog)

    assert state is JobState.FAILED
    assert record.levelno == logging.ERROR
    assert record.exc_info is not None


def _failing(times: int, error: type[httpx2.TransportError]) -> Handler:
    failures = [error] * times

    def handler(request: httpx2.Request) -> httpx2.Response:
        if failures:
            msg = "Server disconnected without sending a response."
            raise failures.pop()(msg, request=request)
        return RUNNING

    return handler


@pytest.mark.parametrize("error", [httpx2.RemoteProtocolError, httpx2.ReadError, httpx2.WriteError])
def test_a_status_request_on_a_connection_just_closed_is_sent_again_at_once(
    error: type[httpx2.TransportError], caplog: pytest.LogCaptureFixture
) -> None:
    wire = Wire(_failing(1, error))

    with caplog.at_level(logging.INFO):
        event = RemoteJob(wire.client, JOB_URL, timing=FAST).poll(0.0)

    assert event == Progress("Transcribing (remote)", 0.5)
    assert wire.sent == ["GET /v1/jobs/run-1"] * 2
    assert [r for r in caplog.records if r.name.startswith("pyscribe")] == []


@pytest.mark.parametrize(
    ("times", "error", "sent"),
    [(2, httpx2.RemoteProtocolError, 2), (1, httpx2.ConnectError, 1), (1, httpx2.ReadTimeout, 1)],
    ids=["closed twice", "refused", "no answer"],
)
def test_an_outage_is_one_warning_line_without_a_traceback(
    times: int, error: type[httpx2.TransportError], sent: int, caplog: pytest.LogCaptureFixture
) -> None:
    wire = Wire(_failing(times, error))

    with caplog.at_level(logging.INFO):
        RemoteJob(wire.client, JOB_URL, timing=FAST).poll(0.0)

    [record] = [r for r in caplog.records if r.name.startswith("pyscribe")]
    assert record.levelno == logging.WARNING
    assert "Remote worker unreachable, will retry" in record.getMessage()
    assert record.exc_info is None
    assert len(wire.sent) == sent


def test_a_status_request_is_not_sent_again_after_an_abort() -> None:
    cancel = CancelSignal()

    def closed_as_the_job_is_aborted(request: httpx2.Request) -> httpx2.Response:
        cancel.set()
        msg = "Server disconnected without sending a response."
        raise httpx2.RemoteProtocolError(msg, request=request)

    wire = Wire(closed_as_the_job_is_aborted)
    with threads_end():
        event = RemoteJob(wire.client, JOB_URL, cancel, timing=FAST).poll(0.0)

    assert event is None
    assert wire.sent == ["GET /v1/jobs/run-1"]
