import logging
import re
from dataclasses import replace

import httpx2
import pytest
from fakes import FakeClock
from remote_harness import (
    FAST,
    JOB_URL,
    Handler,
    Wire,
    status_answer,
    timeouts,
    unreachable,
)

from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcript import Transcript
from pyscribe.engine.api import Done, Failed, Progress
from pyscribe.jobs import transport
from pyscribe.jobs.remote_job import RemoteJob


@pytest.mark.parametrize(
    ("status", "event"),
    [
        (status_answer(JobState.QUEUED), Progress("Waiting on the remote worker", 0.0)),
        (
            status_answer(JobState.RUNNING, stage="Transcribing Mic", progress=0.4),
            Progress("Transcribing Mic (remote)", 0.4),
        ),
        (
            status_answer(
                JobState.RUNNING, stage="Finding speakers", progress=0.9, stage_progress=0.3
            ),
            Progress("Finding speakers (remote)", 0.9, 0.3),
        ),
    ],
)
def test_a_job_that_is_not_finished_reports_its_progress(
    status: httpx2.Response, event: Progress
) -> None:
    wire = Wire(lambda _request: status)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    reported = job.poll(0.0)

    assert reported == event
    assert not job.finished
    assert wire.sent == ["GET /v1/jobs/run-1"]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (status_answer(JobState.FAILED, error="out of memory"), "Remote worker: out of memory"),
        (status_answer(JobState.CANCELLED), "The job was cancelled on the remote worker."),
    ],
)
def test_a_job_that_ended_without_a_transcript_is_failed_and_deleted_on_the_worker(
    status: httpx2.Response, message: str
) -> None:
    wire = Wire(lambda request: status if request.method == "GET" else httpx2.Response(204))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    assert job.poll(0.0) == Failed(message)

    assert job.finished
    assert wire.sent == ["GET /v1/jobs/run-1", "DELETE /v1/jobs/run-1"]
    assert wire.client.is_closed


def test_a_finished_job_is_not_asked_again() -> None:
    wire = Wire(lambda _request: status_answer(JobState.CANCELLED))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)
    asked = len(wire.requests)

    assert job.poll(0.0) is None
    job.cancel()

    assert len(wire.requests) == asked


def test_cancelling_asks_the_worker_to_stop_and_then_deletes_the_job() -> None:
    wire = Wire(lambda _request: httpx2.Response(202))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.cancel()

    assert job.finished
    assert wire.sent == ["POST /v1/jobs/run-1/cancel", "DELETE /v1/jobs/run-1"]
    assert wire.client.is_closed


@pytest.mark.parametrize(
    "handler",
    [unreachable, lambda _request: httpx2.Response(401)],
    ids=["unreachable", "token rejected"],
)
def test_a_cancel_the_worker_does_not_get_is_logged_and_the_job_still_ends(
    handler: Handler, caplog: pytest.LogCaptureFixture
) -> None:
    wire = Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    with caplog.at_level(logging.WARNING, "pyscribe"):
        job.cancel()

    [record] = caplog.records
    assert record.getMessage().startswith(f"Cancelling the remote job {JOB_URL} failed: ")
    assert record.exc_info is None
    assert job.finished
    assert wire.client.is_closed


def test_a_job_that_cannot_be_deleted_on_the_worker_is_logged_and_still_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return unreachable(request)
        return status_answer(JobState.FAILED, error="x")

    wire = Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    with caplog.at_level(logging.WARNING, "pyscribe"):
        assert job.poll(0.0) == Failed("Remote worker: x")

    [record] = caplog.records
    assert record.getMessage() == (
        f"Could not delete the finished job {JOB_URL} on the worker: connection refused"
    )
    assert record.exc_info is None
    assert job.finished
    assert wire.client.is_closed


def test_the_worker_is_asked_at_once_and_then_at_most_once_per_status_interval() -> None:
    wire = Wire(lambda _request: status_answer(JobState.QUEUED))
    just_started = replace(FAST, status_every_s=3600.0, clock=lambda: 5.0)
    job = RemoteJob(wire.client, JOB_URL, timing=just_started)

    first = job.poll(0.0)
    second = job.poll(0.0)

    assert first == Progress("Waiting on the remote worker", 0.0)
    assert second is None
    assert wire.sent == ["GET /v1/jobs/run-1"]


def test_a_worker_that_stays_unreachable_fails_the_job_without_deleting_it() -> None:
    wire = Wire(unreachable)
    job = RemoteJob(wire.client, JOB_URL, timing=replace(FAST, outage_limit_s=0.0))

    assert job.poll(0.0) == Failed("Lost the remote worker for 0 s: connection refused")

    assert job.finished
    assert wire.sent == ["GET /v1/jobs/run-1"]
    assert wire.client.is_closed


def test_a_short_outage_is_waited_out_and_forgotten_once_the_worker_answers() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return status_answer(JobState.QUEUED) if len(wire.sent) == 2 else unreachable(request)

    wire, clock = Wire(handler), FakeClock()
    job = RemoteJob(wire.client, JOB_URL, timing=replace(FAST, clock=clock.now))

    assert job.poll(0.0) is None
    assert job.poll(0.0) == Progress("Waiting on the remote worker", 0.0)
    clock.advance(FAST.outage_limit_s)
    assert job.poll(0.0) is None

    assert not job.finished


TRANSCRIPT = Transcript(utterances=(), model="tiny", language="de")


def _done_worker(request: httpx2.Request) -> httpx2.Response:
    if request.method == "DELETE":
        return httpx2.Response(204)
    if request.url.path.endswith("/transcript"):
        return httpx2.Response(200, content=TRANSCRIPT.model_dump_json())
    return status_answer(JobState.DONE)


def test_a_finished_transcript_stays_on_the_worker_until_it_is_acknowledged() -> None:
    wire = Wire(_done_worker)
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
    wire = Wire(_done_worker)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)
    asked = len(wire.requests)

    assert job.poll(0.0) is None

    assert len(wire.requests) == asked


def test_acknowledging_a_job_without_transcript_changes_nothing() -> None:
    wire = Wire(lambda _request: status_answer(JobState.QUEUED))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)

    job.acknowledge()

    assert wire.sent == ["GET /v1/jobs/run-1"]
    assert not job.finished


def test_acknowledging_a_delivered_transcript_twice_deletes_the_job_once() -> None:
    wire = Wire(_done_worker)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)
    job.acknowledge()
    asked = list(wire.sent)

    job.acknowledge()

    assert asked.count("DELETE /v1/jobs/run-1") == 1
    assert wire.sent == asked
    assert job.finished


def test_a_transcript_that_could_not_be_saved_stays_on_the_worker_when_the_job_is_stopped() -> None:
    wire = Wire(_done_worker)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)
    job.poll(0.0)
    asked = len(wire.requests)

    job.cancel()

    assert len(wire.requests) == asked
    assert job.finished
    assert job.reference == JOB_URL
    assert wire.client.is_closed


def test_a_job_the_worker_would_not_delete_keeps_its_reference_for_a_later_cleanup() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(409, json={"detail": "The job is still stopping; retry."})
        return status_answer(JobState.FAILED, error="x")

    wire = Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    assert job.poll(0.0) == Failed("Remote worker: x")

    assert job.reference == JOB_URL


def test_a_job_that_is_already_gone_from_the_worker_has_nothing_left_to_clean_up() -> None:
    wire = Wire(
        lambda request: (
            status_answer(JobState.FAILED, error="x")
            if request.method == "GET"
            else httpx2.Response(404)
        )
    )
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.poll(0.0)

    assert job.reference is None


def test_a_worker_that_lost_the_job_says_so_and_what_to_do() -> None:
    wire = Wire(lambda _request: httpx2.Response(404, json={"detail": "No job run-1."}))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    event = job.poll(0.0)

    assert isinstance(event, Failed)
    message = event.error
    assert "restarted or cleaned up" in message
    assert "Transcribe again" in message
    assert "HTTP 404" not in message
    assert "No job run-1" not in message
    assert job.finished
    assert job.reference is None
    assert wire.sent == ["GET /v1/jobs/run-1"]


def test_cancelling_bounds_its_requests_so_abort_never_waits_for_the_normal_timeouts() -> None:
    wire = Wire(lambda _request: httpx2.Response(202))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.cancel()

    bound = {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}
    assert wire.sent == ["POST /v1/jobs/run-1/cancel", "DELETE /v1/jobs/run-1"]
    assert timeouts(wire) == [bound, bound]
    assert transport.CANCEL_TIMEOUT.read == 5.0


def test_cancelling_an_unreachable_worker_asks_once_not_twice() -> None:
    wire = Wire(unreachable)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.cancel()

    assert wire.sent == ["POST /v1/jobs/run-1/cancel"]
    assert timeouts(wire)[0]["connect"] == 5.0
    assert job.finished
    assert job.reference == JOB_URL


def test_cancelling_after_the_worker_refused_does_not_try_to_delete() -> None:
    wire = Wire(lambda _request: httpx2.Response(401))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    job.cancel()

    assert wire.sent == ["POST /v1/jobs/run-1/cancel"]


def test_a_status_from_a_newer_worker_is_reported_and_the_job_stays_on_the_worker() -> None:
    wire = Wire(lambda _request: httpx2.Response(200, json={"state": "paused"}))
    job = RemoteJob(wire.client, JOB_URL, update_hint="Update this app.", timing=FAST)

    event = job.poll(0.0)

    assert isinstance(event, Failed)
    assert re.search(r"does not understand.*Update this app", event.error)
    _kept_on_the_worker(job, wire)


def _kept_on_the_worker(job: RemoteJob, wire: Wire) -> None:
    assert job.finished
    assert job.reference == JOB_URL
    assert all(not sent.startswith(("DELETE", "POST")) for sent in wire.sent)


def test_a_status_answered_by_a_server_error_counts_as_an_outage_and_is_asked_again() -> None:
    answers = [httpx2.Response(502, text="bad gateway"), status_answer(JobState.QUEUED)]
    wire = Wire(lambda _request: answers.pop(0))
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    assert job.poll(0.0) is None
    assert job.poll(0.0) == Progress("Waiting on the remote worker", 0.0)

    assert not job.finished


def test_a_transcript_from_a_newer_worker_is_reported_and_the_job_stays_on_the_worker() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/transcript"):
            return httpx2.Response(200, json={"utterances": "spoken words"})
        return status_answer(JobState.DONE)

    wire = Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, update_hint="Update this app.", timing=FAST)

    event = job.poll(0.0)

    assert isinstance(event, Failed)
    assert re.search(r"does not understand.*Update this app\.$", event.error)
    _kept_on_the_worker(job, wire)


def test_a_finished_transcript_the_worker_refuses_to_hand_out_stays_on_the_worker() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/transcript"):
            return httpx2.Response(403, json={"detail": "Forbidden"})
        return status_answer(JobState.DONE)

    wire = Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, timing=FAST)

    event = job.poll(0.0)

    assert isinstance(event, Failed)
    _kept_on_the_worker(job, wire)
