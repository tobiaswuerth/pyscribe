import logging
import socket
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from fakes import WAIT_S, threads_end, wait_until

from pyscribe import __version__
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, Failed, Progress
from pyscribe.jobs import remote
from pyscribe.jobs.protocol import Created
from pyscribe.jobs.remote import RemoteError, RemoteJob, RemoteRunner, RemoteTiming
from pyscribe.jobs.runners import CancelSignal

URL = "http://worker.example"
JOB_URL = f"{URL}/v1/jobs/run-1"
Handler = Callable[[httpx2.Request], httpx2.Response]


class _Wire:
    """A client whose requests go to `handler` and are remembered.

    The question a runner asks about the worker before an upload is answered by `health` and kept
    apart, so that the handler only sees the job's own requests.
    """

    def __init__(self, handler: Handler, health: Handler | None = None) -> None:
        self.requests: list[httpx2.Request] = []
        self.health_requests: list[httpx2.Request] = []
        answer_health = health or (lambda _request: httpx2.Response(200, json={"status": "ok"}))

        def record(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == "/v1/health":
                self.health_requests.append(request)
                return answer_health(request)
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


FAST = RemoteTiming(status_every_s=0.0, retry_delay_s=0.0)
"""Ask the worker on every poll, upload again at once."""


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
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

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
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    assert job.poll(0.0) == Failed(message)

    assert job.finished
    assert wire.sent == ["GET /v1/jobs/run-1", "DELETE /v1/jobs/run-1"]
    assert wire.client.is_closed


def test_a_finished_job_is_not_asked_again() -> None:
    wire = _Wire(lambda _request: _status(JobState.CANCELLED))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)
    asked = len(wire.requests)

    assert job.poll(0.0) is None
    job.cancel()

    assert len(wire.requests) == asked


def test_cancelling_asks_the_worker_to_stop_and_then_deletes_the_job() -> None:
    wire = _Wire(lambda _request: httpx2.Response(202))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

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
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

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
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    with caplog.at_level(logging.ERROR):
        assert job.poll(0.0) == Failed("Remote worker: x")

    assert any(f"Could not delete the finished job {JOB_URL}" in r.message for r in caplog.records)
    assert job.finished
    assert wire.client.is_closed


def test_the_worker_is_asked_at_once_and_then_at_most_once_per_status_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(remote, "monotonic", lambda: 5.0)  # a computer that has just started
    wire = _Wire(lambda _request: _status(JobState.QUEUED))
    job = RemoteJob(wire.client, JOB_URL, timing=replace(FAST, status_every_s=3600.0))

    first = job.poll(0.0)
    second = job.poll(0.0)

    assert first == Progress("Waiting on the remote worker", 0.0)
    assert second is None
    assert wire.sent == ["GET /v1/jobs/run-1"]


def test_a_worker_that_stays_unreachable_fails_the_job_without_deleting_it() -> None:
    wire = _Wire(_unreachable)
    job = RemoteJob(wire.client, JOB_URL, timing=replace(FAST, outage_limit_s=0.0))

    assert job.poll(0.0) == Failed("Lost the remote worker for 0 s: connection refused")

    assert job.finished
    assert wire.sent == ["GET /v1/jobs/run-1"]
    assert wire.client.is_closed


def test_a_short_outage_is_waited_out_and_forgotten_once_the_worker_answers() -> None:
    answers: list[Handler] = [_unreachable, lambda _request: _status(JobState.QUEUED)]

    def handler(request: httpx2.Request) -> httpx2.Response:
        return answers.pop(0)(request)

    wire = _Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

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


def test_a_worker_that_cannot_take_the_job_is_reported_and_the_client_closed(
    run: tuple[Path, RunInfo],
) -> None:
    wire = _Wire(_unreachable)
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)

    with pytest.raises(RemoteError, match=rf"Cannot reach the remote worker at {URL}/v1: "):
        runner.start(*run, TranscriptionOptions(), CancelSignal())

    assert wire.client.is_closed
    assert wire.requests[0].headers["authorization"] == "Bearer fixture-token"


TRANSCRIPT = Transcript(utterances=(), model="tiny", language="de")
CREATED = httpx2.Response(201, content=Created(id="run-1").model_dump_json())


def _done_worker(request: httpx2.Request) -> httpx2.Response:
    if request.method == "DELETE":
        return httpx2.Response(204)
    if request.url.path.endswith("/transcript"):
        return httpx2.Response(200, content=TRANSCRIPT.model_dump_json())
    return _status(JobState.DONE)


def test_a_finished_transcript_stays_on_the_worker_until_it_is_acknowledged() -> None:
    wire = _Wire(_done_worker)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    assert job.poll(0.0) == Done(TRANSCRIPT)

    assert wire.sent == ["GET /v1/jobs/run-1", "GET /v1/jobs/run-1/transcript"]
    finished_before, reference_before = job.finished, job.reference
    assert (finished_before, reference_before) == (False, JOB_URL)
    assert wire.client.is_closed is False

    job.acknowledge()

    assert wire.sent[2:] == ["DELETE /v1/jobs/run-1"]
    assert job.finished
    assert job.reference is None
    assert wire.client.is_closed


def test_a_delivered_transcript_is_not_downloaded_again_while_waiting_for_the_acknowledgement() -> (
    None
):
    wire = _Wire(_done_worker)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)
    asked = len(wire.requests)

    assert job.poll(0.0) is None

    assert len(wire.requests) == asked


def test_acknowledging_twice_or_a_job_without_transcript_changes_nothing() -> None:
    wire = _Wire(lambda _request: _status(JobState.QUEUED))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)

    job.acknowledge()

    assert wire.sent == ["GET /v1/jobs/run-1"]
    assert not job.finished


def test_a_transcript_that_could_not_be_saved_stays_on_the_worker_when_the_job_is_stopped() -> None:
    wire = _Wire(_done_worker)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)
    asked = len(wire.requests)

    job.cancel()

    assert len(wire.requests) == asked  # no cancel, no delete: it can be fetched by hand
    assert job.finished
    assert job.reference == JOB_URL
    assert wire.client.is_closed


def test_a_job_the_worker_would_not_delete_keeps_its_reference_for_a_later_cleanup() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(409, json={"detail": "The job is still stopping; retry."})
        return _status(JobState.FAILED, error="x")

    wire = _Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    assert job.poll(0.0) == Failed("Remote worker: x")

    assert job.reference == JOB_URL


def test_a_job_that_is_already_gone_from_the_worker_has_nothing_left_to_clean_up() -> None:
    wire = _Wire(
        lambda request: (
            _status(JobState.FAILED, error="x") if request.method == "GET" else httpx2.Response(404)
        )
    )
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.poll(0.0)

    assert job.reference is None


def test_a_worker_that_lost_the_job_says_so_and_what_to_do() -> None:
    wire = _Wire(lambda _request: httpx2.Response(404, json={"detail": "No job run-1."}))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    with pytest.raises(RemoteError) as raised:
        job.poll(0.0)

    message = str(raised.value)
    assert "restarted or cleaned up" in message
    assert "Transcribe again" in message
    assert "HTTP 404" not in message
    assert "No job run-1" not in message


def _timeouts(wire: _Wire) -> list[dict[str, float | None]]:
    return [dict(r.extensions["timeout"]) for r in wire.requests]


def test_cancelling_bounds_its_requests_so_abort_never_waits_for_the_normal_timeouts() -> None:
    wire = _Wire(lambda _request: httpx2.Response(202))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.cancel()

    bound = {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}
    assert wire.sent == ["POST /v1/jobs/run-1/cancel", "DELETE /v1/jobs/run-1"]
    assert _timeouts(wire) == [bound, bound]
    assert remote.CANCEL_TIMEOUT.read == 5.0


def test_cancelling_an_unreachable_worker_asks_once_not_twice() -> None:
    wire = _Wire(_unreachable)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.cancel()

    assert wire.sent == ["POST /v1/jobs/run-1/cancel"]
    assert _timeouts(wire)[0]["connect"] == 5.0
    assert job.finished
    assert job.reference == JOB_URL  # the worker still has it: cleaned up at the next start


def test_cancelling_after_the_worker_refused_does_not_try_to_delete() -> None:
    wire = _Wire(lambda _request: httpx2.Response(401))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.cancel()

    assert wire.sent == ["POST /v1/jobs/run-1/cancel"]


# Uploads ------------------------------------------------------------------------------------


def _start(
    wire: _Wire,
    run: tuple[Path, RunInfo],
    cancel: CancelSignal | None = None,
    timing: RemoteTiming = FAST,
) -> RemoteJob:
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=timing)
    return runner.start(*run, TranscriptionOptions(), cancel or CancelSignal())


def test_an_upload_that_fails_on_the_network_is_tried_again_with_the_files(
    run: tuple[Path, RunInfo], caplog: pytest.LogCaptureFixture
) -> None:
    answers: list[Handler] = [
        _unreachable,
        _write_failed,
        lambda _request: CREATED,
    ]
    bodies: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.read())
        return answers.pop(0)(request)

    wire = _Wire(handler)

    with caplog.at_level(logging.WARNING):
        job = _start(wire, run)

    assert wire.sent == ["POST /v1/jobs"] * 3
    assert all(b"audio" in body for body in bodies)  # every attempt sent the file again
    assert job.reference == JOB_URL
    assert not wire.client.is_closed
    assert caplog.text.count("Upload to http://worker.example/v1 failed") == 2


def _write_failed(request: httpx2.Request) -> httpx2.Response:
    msg = "connection reset while sending"
    raise httpx2.WriteError(msg, request=request)


def test_an_upload_gives_up_after_a_bounded_number_of_attempts(run: tuple[Path, RunInfo]) -> None:
    wire = _Wire(_unreachable)

    with pytest.raises(RemoteError, match=rf"Cannot reach the remote worker at {URL}/v1: "):
        _start(wire, run)

    assert wire.sent == ["POST /v1/jobs"] * remote.UPLOAD_ATTEMPTS
    assert wire.client.is_closed


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: _raise(httpx2.ReadTimeout("no answer", request=request)),
        lambda _request: httpx2.Response(500, text="boom"),
        lambda _request: httpx2.Response(401),
    ],
    ids=["no answer after the upload", "server error", "token rejected"],
)
def test_an_upload_the_worker_may_have_received_is_not_repeated(
    handler: Handler, run: tuple[Path, RunInfo]
) -> None:
    wire = _Wire(handler)

    with pytest.raises(RemoteError):
        _start(wire, run)

    assert wire.sent == ["POST /v1/jobs"]  # a second job on the worker would run for nothing


def _raise(error: Exception) -> httpx2.Response:
    raise error


def test_an_abort_between_two_attempts_ends_the_upload(run: tuple[Path, RunInfo]) -> None:
    cancel = CancelSignal()

    def handler(request: httpx2.Request) -> httpx2.Response:
        cancel.set()
        return _unreachable(request)

    wire = _Wire(handler)

    with pytest.raises(RemoteError):
        _start(wire, run, cancel)

    wait_until(lambda: wire.client.is_closed)
    assert wire.sent == ["POST /v1/jobs"]


def test_abort_does_not_wait_for_an_upload_and_the_job_it_creates_is_deleted(
    run: tuple[Path, RunInfo],
) -> None:
    uploading, answered = threading.Event(), threading.Event()
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(f"{request.method} {request.url.path}")
        if request.method == "POST":
            uploading.set()
            assert answered.wait(WAIT_S)
            return CREATED
        return httpx2.Response(204)

    def new_client() -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(handler))

    cancel = CancelSignal()
    outcome: list[RemoteError] = []

    def start() -> None:
        try:
            RemoteRunner(URL, "fixture-token", client=new_client, timing=FAST).start(
                *run, TranscriptionOptions(), cancel
            )
        except RemoteError as error:
            outcome.append(error)

    starter = threading.Thread(target=start)
    starter.start()
    assert uploading.wait(WAIT_S)
    cancel.set()
    starter.join(10)

    assert not starter.is_alive()  # Abort did not wait for the worker's answer
    assert [str(e) for e in outcome] == ["The upload was aborted."]

    answered.set()  # the worker accepts the upload after all
    wait_until(lambda: "DELETE /v1/jobs/run-1" in seen)


# Jobs a crashed app left on the worker -------------------------------------------------------


def _release(handler: Handler, reference: str) -> tuple[bool, _Wire]:
    wire = _Wire(handler)
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)
    return runner.release(reference), wire


def test_an_orphaned_job_is_deleted_on_the_worker_with_a_bounded_request() -> None:
    released, wire = _release(lambda _request: httpx2.Response(204), JOB_URL)

    assert released
    assert wire.sent == ["DELETE /v1/jobs/run-1"]
    assert wire.requests[0].headers["authorization"] == "Bearer fixture-token"
    assert _timeouts(wire) == [{"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}]
    assert wire.client.is_closed


def test_an_orphaned_job_the_worker_no_longer_has_is_released_too() -> None:
    released, _ = _release(lambda _request: httpx2.Response(404), JOB_URL)

    assert released


@pytest.mark.parametrize(
    "reference",
    [
        "http://other-worker.example/v1/jobs/run-1",
        f"{URL}/v1/jobs/../health",
        f"{URL}/v1/jobs/",
        f"{URL}/v1/health",
        "",
    ],
)
def test_a_reference_to_somewhere_else_is_left_alone_and_never_gets_the_token(
    reference: str,
) -> None:
    released, wire = _release(lambda _request: httpx2.Response(204), reference)

    assert not released
    assert wire.requests == []


@pytest.mark.parametrize(
    "handler",
    [_unreachable, lambda _request: httpx2.Response(409), lambda _request: httpx2.Response(401)],
)
def test_an_orphan_that_cannot_be_deleted_now_raises_so_it_is_kept(handler: Handler) -> None:
    with pytest.raises((httpx2.HTTPError, RemoteError)):
        _release(handler, JOB_URL)


def test_a_job_the_worker_accepted_after_abort_that_cannot_be_deleted_is_logged_and_closed(
    run: tuple[Path, RunInfo], caplog: pytest.LogCaptureFixture
) -> None:
    uploading, answered = threading.Event(), threading.Event()
    clients: list[httpx2.Client] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            uploading.set()
            assert answered.wait(WAIT_S)
            return CREATED
        return httpx2.Response(500, text="boom")

    def new_client() -> httpx2.Client:
        clients.append(httpx2.Client(transport=httpx2.MockTransport(handler)))
        return clients[-1]

    cancel = CancelSignal()

    def start() -> None:
        with pytest.raises(RemoteError):
            RemoteRunner(URL, "t", client=new_client, timing=FAST).start(
                *run, TranscriptionOptions(), cancel
            )

    starter = threading.Thread(target=start)
    starter.start()
    assert uploading.wait(WAIT_S)
    cancel.set()
    starter.join(10)
    assert not starter.is_alive()

    with caplog.at_level(logging.WARNING):
        answered.set()
        wait_until(lambda: all(c.is_closed for c in clients) and len(clients) == 2)

    assert "Could not delete the aborted job on the worker" in caplog.text


def test_abort_does_not_wait_for_a_worker_that_accepts_the_connection_and_never_answers(
    run: tuple[Path, RunInfo],
) -> None:
    # The upload Abort leaves behind ends once the worker drops the connection.
    with threads_end(), socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(WAIT_S)
        url = f"http://127.0.0.1:{server.getsockname()[1]}"
        cancel = CancelSignal()
        outcome: list[RemoteError] = []

        def start() -> None:
            try:
                RemoteRunner(url, "fixture-token").start(*run, TranscriptionOptions(), cancel)
            except RemoteError as error:
                outcome.append(error)

        starter = threading.Thread(target=start)
        starter.start()
        connection, _ = server.accept()  # the worker takes the upload and never replies
        with connection:
            cancel.set()
            starter.join(10)

            assert not starter.is_alive()
            assert [str(e) for e in outcome] == ["The upload was aborted."]


def test_the_client_keeps_its_normal_timeout_after_an_upload(run: tuple[Path, RunInfo]) -> None:
    wire = _Wire(lambda _request: CREATED)
    normal = wire.client.timeout

    _start(wire, run)

    assert _timeouts(wire) == [{"connect": 10.0, "read": 600.0, "write": 30.0, "pool": 30.0}]
    assert wire.client.timeout == normal


def test_the_client_keeps_its_normal_timeout_after_deleting_an_orphan() -> None:
    wire = _Wire(lambda _request: httpx2.Response(204))
    normal = wire.client.timeout

    RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST).release(JOB_URL)

    assert wire.client.timeout == normal


def test_the_client_is_closed_when_the_upload_fails_for_another_reason(
    run: tuple[Path, RunInfo],
) -> None:
    folder, info = run
    (folder / info.tracks[0].file).unlink()  # the recording's file vanished
    wire = _Wire(lambda _request: CREATED)

    with pytest.raises(FileNotFoundError):
        _start(wire, run)

    assert wire.client.is_closed


def test_a_job_the_runner_starts_asks_the_worker_as_often_as_the_runner_says(
    run: tuple[Path, RunInfo],
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and "/jobs/" in request.url.path:
            return _status(JobState.QUEUED)
        return CREATED

    wire = _Wire(handler)
    job = _start(wire, run)  # FAST: ask on every poll

    job.poll(0.0)
    job.poll(0.0)

    assert [line for line in wire.sent if line.startswith("GET")] == ["GET /v1/jobs/run-1"] * 2


def test_the_upload_waits_between_attempts_and_stops_when_aborted(
    run: tuple[Path, RunInfo],
) -> None:
    waits: list[float] = []

    class Recording(CancelSignal):
        def wait(self, timeout: float) -> bool:
            waits.append(timeout)
            return False

    answers: list[Handler] = [_unreachable, _unreachable, lambda _request: CREATED]

    def handler(request: httpx2.Request) -> httpx2.Response:
        return answers.pop(0)(request)

    wire = _Wire(handler)

    _start(wire, run, Recording(), replace(FAST, retry_delay_s=7.5))

    assert waits == [7.5, 7.5]


def test_an_upload_is_attempted_three_times_before_giving_up(run: tuple[Path, RunInfo]) -> None:
    wire = _Wire(_unreachable)

    with pytest.raises(RemoteError):
        _start(wire, run)

    assert len(wire.requests) == 3


def test_the_upload_thread_does_not_keep_the_app_alive(run: tuple[Path, RunInfo]) -> None:
    daemon: list[bool] = []

    def handler(_request: httpx2.Request) -> httpx2.Response:
        daemon.append(threading.current_thread().daemon)
        return CREATED

    _start(_Wire(handler), run)

    assert daemon == [True]


def test_a_reference_that_is_not_a_job_of_this_worker_is_not_released() -> None:
    released, wire = _release(lambda _request: httpx2.Response(204), f"{URL}/v1/jobs/")

    assert released is False
    assert wire.requests == []


# Abort, interrupting what is in flight ------------------------------------------------------


def test_an_upload_aborted_on_its_way_stops_reading_the_files_and_lets_go_of_them(
    run: tuple[Path, RunInfo],
) -> None:
    directory, info = run
    track = directory / info.tracks[0].file
    track.write_bytes(b"x" * 1_000_000)
    cancel = CancelSignal()

    def abort_while_the_worker_answers(_request: httpx2.Request) -> httpx2.Response:
        cancel.set()  # Abort comes after the question and before the body is read
        return httpx2.Response(200, json={"status": "ok"})

    def never_gets_a_body(_request: httpx2.Request) -> httpx2.Response:
        pytest.fail("the body was sent although the job was aborted")

    wire = _Wire(never_gets_a_body, abort_while_the_worker_answers)

    # Abort does not wait for the upload, which ends on its own. Only then is the file looked at:
    # on Linux and macOS it could be renamed even while open.
    with threads_end(), pytest.raises(RemoteError, match="aborted"):
        _start(wire, run, cancel)

    assert _renamable(track)


def _renamable(path: Path) -> bool:
    try:
        path.rename(path.with_name("renamed.flac"))
    except OSError:
        return False
    return True


def test_an_upload_that_was_aborted_before_it_began_sends_nothing(
    run: tuple[Path, RunInfo],
) -> None:
    cancel = CancelSignal()
    cancel.set()
    wire = _Wire(lambda _request: CREATED)

    with pytest.raises(RemoteError, match="aborted"):
        _start(wire, run, cancel)

    assert wire.requests == []
    assert wire.health_requests == []


def test_abort_does_not_wait_for_a_status_request_the_worker_is_slow_to_answer() -> None:
    cancel = CancelSignal()
    slow = threading.Event()
    asking = threading.Event()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            asking.set()
            slow.wait(WAIT_S)
        return httpx2.Response(202)

    wire = _Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, cancel, timing=FAST)
    polled: list[object] = []
    # The status request Abort leaves behind ends once the worker answers.
    with threads_end():
        poller = threading.Thread(target=lambda: polled.append(job.poll(0.0)))
        poller.start()
        assert asking.wait(WAIT_S)

        cancel.set()
        poller.join(5)
        returned = not poller.is_alive()
        slow.set()

    assert returned
    assert polled == [None]
    assert not job.finished


# What the worker says about itself ------------------------------------------------------------


def _health(**fields: object) -> Handler:
    return lambda _request: httpx2.Response(200, json={"status": "ok", **fields})


def test_a_worker_without_a_hugging_face_token_refuses_speaker_separation_before_the_upload(
    run: tuple[Path, RunInfo],
) -> None:
    wire = _Wire(lambda _request: CREATED, _health(version=__version__, hf_token=False))
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)

    with pytest.raises(RemoteError, match="no Hugging Face token") as refused:
        runner.start(*run, TranscriptionOptions(diarize=True), CancelSignal())

    assert "RemoteError" not in str(refused.value)
    assert wire.requests == []  # nothing was uploaded
    assert wire.client.is_closed


@pytest.mark.parametrize(
    ("health", "diarize"),
    [
        (_health(hf_token=False), False),
        (_health(hf_token=True), True),
        (_health(), True),  # an older worker does not say
        (_unreachable, True),
        (lambda _request: httpx2.Response(200, content=b"<html>"), True),
    ],
    ids=["no speakers", "has a token", "does not say", "unreachable", "not json"],
)
def test_the_upload_goes_ahead_unless_the_worker_says_it_lacks_a_token(
    health: Handler, run: tuple[Path, RunInfo], *, diarize: bool
) -> None:
    wire = _Wire(lambda _request: CREATED, health)
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)

    job = runner.start(*run, TranscriptionOptions(diarize=diarize), CancelSignal())

    assert job.reference == JOB_URL


@pytest.mark.parametrize(
    ("worker", "app", "expected"),
    [
        ("2.0.0", "2.0.0", ""),
        ("2.0.0", "2.1.0", "The worker runs PyScribe 2.0.0, this app 2.1.0: update the worker."),
        (
            "",
            "2.1.0",
            "The worker runs PyScribe an older version, this app 2.1.0: update the worker.",
        ),
        ("2.2.0", "2.1.0", "The worker runs PyScribe 2.2.0, this app 2.1.0: update this app."),
        (
            "2.2.0rc1",
            "2.1.0",
            "The worker runs PyScribe 2.2.0rc1, this app 2.1.0: update the older of the two.",
        ),
    ],
)
def test_a_version_mismatch_names_the_side_to_update(worker: str, app: str, expected: str) -> None:
    assert remote.update_hint(worker, app) == expected


def test_a_job_the_worker_cannot_parse_says_which_side_to_update(run: tuple[Path, RunInfo]) -> None:
    detail = "1 validation error for Manifest\noptions.model\n  Value error, Unknown model preset"

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(422, json={"detail": detail})

    wire = _Wire(handler, _health(version="1.0.0"))

    with pytest.raises(RemoteError) as refused:
        _start(wire, run)

    message = str(refused.value)
    assert "HTTP 422" in message
    assert "update the worker" in message
    assert '{"detail"' not in message  # the text of the answer, not its JSON wrapping


def test_the_body_of_a_proxy_error_page_is_shortened(run: tuple[Path, RunInfo]) -> None:
    page = "<html>" + "bad gateway " * 500 + "</html>"
    wire = _Wire(lambda _request: httpx2.Response(502, text=page))

    with pytest.raises(RemoteError) as refused:
        _start(wire, run)

    assert len(str(refused.value)) < 400
    assert str(refused.value).count("...") == 1


def test_an_ok_answer_that_is_no_job_says_the_address_is_not_a_worker(
    run: tuple[Path, RunInfo],
) -> None:
    wire = _Wire(lambda _request: httpx2.Response(201, content=b"<html>proxy</html>"))

    with pytest.raises(RemoteError, match="not a PyScribe worker"):
        _start(wire, run)

    assert wire.client.is_closed


def test_a_status_from_a_newer_worker_is_reported_with_the_side_to_update() -> None:
    wire = _Wire(lambda _request: httpx2.Response(200, json={"state": "paused"}))
    job = RemoteJob(wire.client, JOB_URL, update_hint="Update this app.", timing=FAST)

    with pytest.raises(RemoteError, match=r"does not understand.*Update this app"):
        job.poll(0.0)


def test_the_runner_quiets_the_http_library_which_logs_every_poll() -> None:
    logging.getLogger("httpx2").setLevel(logging.NOTSET)

    RemoteRunner(URL, "fixture-token")

    assert logging.getLogger("httpx2").level == logging.WARNING


def test_a_status_answered_by_a_server_error_counts_as_an_outage_and_is_asked_again() -> None:
    answers = [httpx2.Response(502, text="bad gateway"), _status(JobState.QUEUED)]
    wire = _Wire(lambda _request: answers.pop(0))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    assert job.poll(0.0) is None
    assert job.poll(0.0) == Progress("Waiting on the remote worker", 0.0)

    assert not job.finished
