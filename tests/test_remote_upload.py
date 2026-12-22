import logging
import threading
from dataclasses import replace
from pathlib import Path
from typing import override

import httpx2
import pytest
from hang_guards import joined, threads_end, wait_released
from remote_harness import (
    CREATED,
    FAST,
    JOB_URL,
    URL,
    Handler,
    Wire,
    recorded_run,
    start_job,
    status_answer,
    timeouts,
    unreachable,
)

from pyscribe import __version__
from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs import compatibility, upload
from pyscribe.jobs.protocol import Created
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.remote_job import RemoteError
from pyscribe.jobs.runners import CancelSignal


@pytest.fixture
def run(tmp_path: Path) -> tuple[Path, RunInfo]:
    return recorded_run(tmp_path)


def test_the_runner_is_called_remote() -> None:
    assert RemoteRunner(URL, "token").name == "remote"


def test_a_worker_that_cannot_take_the_job_is_reported_and_the_client_closed(
    run: tuple[Path, RunInfo],
) -> None:
    wire = Wire(unreachable)
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)

    with pytest.raises(RemoteError, match=rf"Cannot reach the remote worker at {URL}/v1: "):
        runner.start(*run, TranscriptionOptions(), CancelSignal())

    assert wire.client.is_closed
    assert wire.requests[0].headers["authorization"] == "Bearer fixture-token"


def test_certificates_that_cannot_be_read_are_named_as_the_reason(
    run: tuple[Path, RunInfo],
) -> None:
    def no_certificates() -> httpx2.Client:
        raise FileNotFoundError(2, "No such file or directory")

    runner = RemoteRunner(URL, "fixture-token", client=no_certificates, timing=FAST)

    with pytest.raises(RemoteError, match=r"certificates .*No such file.*SSL_CERT_FILE"):
        runner.start(*run, TranscriptionOptions(), CancelSignal())


def test_an_upload_that_fails_on_the_network_is_tried_again_with_the_files(
    run: tuple[Path, RunInfo], caplog: pytest.LogCaptureFixture
) -> None:
    answers: list[Handler] = [
        unreachable,
        _write_failed,
        lambda _request: CREATED,
    ]
    bodies: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.read())
        return answers.pop(0)(request)

    wire = Wire(handler)

    with caplog.at_level(logging.WARNING):
        job = start_job(wire, run)

    assert wire.sent == ["POST /v1/jobs"] * 3
    assert all(b"audio" in body for body in bodies)
    assert job.reference == JOB_URL
    assert not wire.client.is_closed
    assert caplog.text.count("Upload to http://worker.example/v1 failed") == 2


def _write_failed(request: httpx2.Request) -> httpx2.Response:
    msg = "connection reset while sending"
    raise httpx2.WriteError(msg, request=request)


def test_an_upload_gives_up_after_a_bounded_number_of_attempts(run: tuple[Path, RunInfo]) -> None:
    wire = Wire(unreachable)

    with pytest.raises(RemoteError, match=rf"Cannot reach the remote worker at {URL}/v1: "):
        start_job(wire, run)

    assert wire.sent == ["POST /v1/jobs"] * upload.UPLOAD_ATTEMPTS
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
    wire = Wire(handler)

    with pytest.raises(RemoteError):
        start_job(wire, run)

    assert wire.sent == ["POST /v1/jobs"]


def _raise(error: Exception) -> httpx2.Response:
    raise error


def test_the_client_keeps_its_normal_timeout_after_an_upload(run: tuple[Path, RunInfo]) -> None:
    wire = Wire(lambda _request: CREATED)
    normal = wire.client.timeout

    start_job(wire, run)

    assert timeouts(wire) == [{"connect": 10.0, "read": 600.0, "write": 30.0, "pool": 30.0}]
    assert wire.client.timeout == normal


def test_the_client_is_closed_when_the_upload_fails_for_another_reason(
    run: tuple[Path, RunInfo],
) -> None:
    folder, info = run
    (folder / info.tracks[0].file).unlink()
    wire = Wire(lambda _request: CREATED)

    with pytest.raises(FileNotFoundError):
        start_job(wire, run)

    assert wire.client.is_closed


def test_a_job_the_runner_starts_asks_the_worker_as_often_as_the_runner_says(
    run: tuple[Path, RunInfo],
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET" and "/jobs/" in request.url.path:
            return status_answer(JobState.QUEUED)
        return CREATED

    wire = Wire(handler)
    job = start_job(wire, run)

    job.poll(0.0)
    job.poll(0.0)

    assert [line for line in wire.sent if line.startswith("GET")] == ["GET /v1/jobs/run-1"] * 2


def test_the_upload_waits_between_attempts_and_stops_when_aborted(
    run: tuple[Path, RunInfo],
) -> None:
    waits: list[float] = []

    class Recording(CancelSignal):
        @override
        def wait(self, timeout: float) -> bool:
            waits.append(timeout)
            return False

    answers: list[Handler] = [unreachable, unreachable, lambda _request: CREATED]

    def handler(request: httpx2.Request) -> httpx2.Response:
        return answers.pop(0)(request)

    wire = Wire(handler)

    start_job(wire, run, Recording(), replace(FAST, retry_delay_s=7.5))

    assert waits == [7.5, 7.5]


def test_an_upload_is_attempted_three_times_before_giving_up(run: tuple[Path, RunInfo]) -> None:
    wire = Wire(unreachable)

    with pytest.raises(RemoteError):
        start_job(wire, run)

    assert len(wire.requests) == 3


def test_the_upload_thread_does_not_keep_the_app_alive(run: tuple[Path, RunInfo]) -> None:
    daemon: list[bool] = []

    def handler(_request: httpx2.Request) -> httpx2.Response:
        daemon.append(threading.current_thread().daemon)
        return CREATED

    start_job(Wire(handler), run)

    assert daemon == [True]


def _health(**fields: object) -> Handler:
    return lambda _request: httpx2.Response(200, json={"status": "ok", **fields})


def test_a_worker_without_a_hugging_face_token_refuses_speaker_separation_before_the_upload(
    run: tuple[Path, RunInfo],
) -> None:
    wire = Wire(lambda _request: CREATED, _health(version=__version__, hf_token=False))
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)

    with pytest.raises(RemoteError, match="no Hugging Face token") as refused:
        runner.start(*run, TranscriptionOptions(diarize=True), CancelSignal())

    assert "RemoteError" not in str(refused.value)
    assert "`uvx --from huggingface_hub hf auth login`" in str(refused.value)
    assert wire.requests == []
    assert wire.client.is_closed


@pytest.mark.parametrize(
    ("health", "diarize"),
    [
        (_health(hf_token=False), False),
        (_health(hf_token=True), True),
        (_health(), True),
        (unreachable, True),
        (lambda _request: httpx2.Response(200, content=b"<html>"), True),
    ],
    ids=["no speakers", "has a token", "does not say", "unreachable", "not json"],
)
def test_the_upload_goes_ahead_unless_the_worker_says_it_lacks_a_token(
    health: Handler, run: tuple[Path, RunInfo], *, diarize: bool
) -> None:
    wire = Wire(lambda _request: CREATED, health)
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)

    job = runner.start(*run, TranscriptionOptions(diarize=diarize), CancelSignal())

    assert job.reference == JOB_URL


@pytest.mark.parametrize(
    ("worker", "app", "expected"),
    [
        ("2.0.0", "2.0.0", ""),
        ("2.0.0", "2.1.0", "The worker runs PyScribe 2.0.0, this app 2.1.0: update the worker."),
        ("", "2.1.0", "The worker runs an older PyScribe, this app 2.1.0: update the worker."),
        ("2.2.0", "2.1.0", "The worker runs PyScribe 2.2.0, this app 2.1.0: update this app."),
        (
            "2.2.0rc1",
            "2.1.0",
            "The worker runs PyScribe 2.2.0rc1, this app 2.1.0: update the older of the two.",
        ),
    ],
)
def test_a_version_mismatch_names_the_side_to_update(worker: str, app: str, expected: str) -> None:
    assert compatibility.update_hint(worker, app) == expected


def test_a_job_the_worker_cannot_parse_says_which_side_to_update(run: tuple[Path, RunInfo]) -> None:
    detail = "1 validation error for Manifest\noptions.model\n  Value error, Unknown model preset"

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(422, json={"detail": detail})

    wire = Wire(handler, _health(version="1.0.0"))

    with pytest.raises(RemoteError) as refused:
        start_job(wire, run)

    message = str(refused.value)
    assert "HTTP 422" in message
    assert "update the worker" in message
    assert '{"detail"' not in message


def test_the_body_of_a_proxy_error_page_is_shortened(run: tuple[Path, RunInfo]) -> None:
    page = "<html>" + "bad gateway " * 500 + "</html>"
    wire = Wire(lambda _request: httpx2.Response(502, text=page))

    with pytest.raises(RemoteError) as refused:
        start_job(wire, run)

    assert len(str(refused.value)) < 400
    assert str(refused.value).count("...") == 1


def test_an_ok_answer_that_is_no_job_says_the_address_is_not_a_worker(
    run: tuple[Path, RunInfo],
) -> None:
    wire = Wire(lambda _request: httpx2.Response(201, content=b"<html>proxy</html>"))

    with pytest.raises(RemoteError, match="not a PyScribe worker"):
        start_job(wire, run)

    assert wire.client.is_closed


class _CountedWaits(threading.Event):
    def __init__(self) -> None:
        super().__init__()
        self.woken_again = threading.Event()
        self._waits = 0

    @override
    def wait(self, timeout: float | None = None) -> bool:
        self._waits += 1
        if self._waits > 1:
            self.woken_again.set()
        return super().wait(timeout)


def test_an_upload_that_outlasts_the_wake_interval_is_still_waited_for() -> None:
    created = Created(id="job-1")
    done = _CountedWaits()

    def send() -> Created:
        wait_released(done.woken_again, "the upload was never waited for again")
        return created

    with threads_end():
        abandoned: list[object] = []
        pending = upload.Upload(send, abandoned.append, wake_s=0, done=done)
        results: list[Created | None] = []
        waiter = threading.Thread(target=lambda: results.append(pending.created()))
        waiter.start()
        joined(waiter)

    assert results == [created]
    assert abandoned == []
