import logging
import socket
import threading
from pathlib import Path
from typing import override

import httpx2
import pytest
from hang_guards import WAIT_S, joined, threads_end, wait_released, wait_until
from remote_harness import (
    CREATED,
    FAST,
    JOB_URL,
    URL,
    Wire,
    recorded_run,
    start_job,
    unreachable,
)

from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.remote_job import RemoteError, RemoteJob
from pyscribe.jobs.runners import CancelSignal
from pyscribe.jobs.transport import UnreachableError, get_unless_aborted


@pytest.fixture
def run(tmp_path: Path) -> tuple[Path, RunInfo]:
    return recorded_run(tmp_path)


def test_an_abort_between_two_attempts_ends_the_upload(run: tuple[Path, RunInfo]) -> None:
    cancel = CancelSignal()

    def handler(request: httpx2.Request) -> httpx2.Response:
        cancel.set()
        return unreachable(request)

    wire = Wire(handler)

    with pytest.raises(RemoteError):
        start_job(wire, run, cancel)

    wait_until(lambda: wire.client.is_closed, what="the client to be closed")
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
            wait_released(answered, "the test never let the worker answer")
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
    joined(starter)
    assert [str(e) for e in outcome] == ["The upload was aborted."]

    answered.set()
    wait_until(
        lambda: "DELETE /v1/jobs/run-1" in seen, what="the worker to receive the delete request"
    )


def test_a_job_the_worker_accepted_after_abort_that_cannot_be_deleted_is_logged_and_closed(
    run: tuple[Path, RunInfo], caplog: pytest.LogCaptureFixture
) -> None:
    uploading, answered = threading.Event(), threading.Event()
    clients: list[httpx2.Client] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            uploading.set()
            wait_released(answered, "the test never let the worker answer")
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
    joined(starter)

    with caplog.at_level(logging.WARNING):
        answered.set()
        wait_until(
            lambda: all(c.is_closed for c in clients) and len(clients) == 2,
            what="every client to be closed",
        )

    [record] = [r for r in caplog.records if r.name.startswith("pyscribe")]
    assert record.getMessage().startswith("Could not delete the aborted job on the worker: ")
    assert "HTTP 500 boom" in record.getMessage()
    assert record.exc_info is None


def test_abort_does_not_wait_for_a_worker_that_accepts_the_connection_and_never_answers(
    run: tuple[Path, RunInfo],
) -> None:
    with threads_end(), socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(WAIT_S)
        url = f"http://127.0.0.1:{server.getsockname()[1]}"
        cancel = CancelSignal()
        outcome: list[RemoteError] = []

        def start() -> None:
            try:
                RemoteRunner(url, "fixture-token", timing=FAST).start(
                    *run, TranscriptionOptions(), cancel
                )
            except RemoteError as error:
                outcome.append(error)

        starter = threading.Thread(target=start)
        starter.start()
        connection, _ = server.accept()
        with connection:
            cancel.set()
            joined(starter)
            assert [str(e) for e in outcome] == ["The upload was aborted."]


def test_an_upload_aborted_on_its_way_stops_reading_the_files_and_lets_go_of_them(
    run: tuple[Path, RunInfo],
) -> None:
    directory, info = run
    track = directory / info.tracks[0].file
    track.write_bytes(b"x" * 1_000_000)
    cancel = CancelSignal()

    def abort_while_the_worker_answers(_request: httpx2.Request) -> httpx2.Response:
        cancel.set()
        return httpx2.Response(200, json={"status": "ok"})

    def never_gets_a_body(_request: httpx2.Request) -> httpx2.Response:
        pytest.fail("the body was sent although the job was aborted")

    wire = Wire(never_gets_a_body, abort_while_the_worker_answers)

    # The file is looked at only once the upload has ended: on Linux and macOS it could be renamed
    # even while open.
    with threads_end(), pytest.raises(RemoteError, match="aborted"):
        start_job(wire, run, cancel)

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
    wire = Wire(lambda _request: CREATED)

    with pytest.raises(RemoteError, match="aborted"):
        start_job(wire, run, cancel)

    assert wire.requests == []
    assert wire.health_requests == []


def test_abort_does_not_wait_for_a_status_request_the_worker_is_slow_to_answer() -> None:
    cancel = CancelSignal()
    slow = threading.Event()
    asking = threading.Event()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            asking.set()
            wait_released(slow, "the test never let the worker answer")
        return httpx2.Response(202)

    wire = Wire(handler)
    job = RemoteJob(wire.client, JOB_URL, cancel, timing=FAST)
    polled: list[object] = []
    with threads_end():
        poller = threading.Thread(target=lambda: polled.append(job.poll(0.0)))
        poller.start()
        assert asking.wait(WAIT_S)

        cancel.set()
        try:
            joined(poller)
        finally:
            slow.set()

    assert polled == [None]
    assert not job.finished


class _TellsWhenWaitedFor(CancelSignal):
    def __init__(self) -> None:
        super().__init__()
        self.waited_for = threading.Event()

    @override
    def wait(self, timeout: float) -> bool:
        self.waited_for.set()
        return super().wait(timeout)


def test_abort_ends_the_wait_between_two_status_requests() -> None:
    cancel = _TellsWhenWaitedFor()
    wire = Wire(lambda _request: httpx2.Response(202))
    job = RemoteJob(wire.client, JOB_URL, cancel, timing=FAST)
    polled: list[object] = []
    poller = threading.Thread(target=lambda: polled.append(job.poll(2 * WAIT_S)), daemon=True)
    poller.start()
    assert cancel.waited_for.wait(WAIT_S)

    cancel.set()

    joined(poller)
    assert polled == [None]
    assert wire.sent == []


def test_a_status_request_left_without_an_answer_counts_as_an_outage() -> None:
    release = threading.Event()

    def handler(request: httpx2.Request) -> httpx2.Response:
        del request
        wait_released(release, "the test never let the worker answer")
        return httpx2.Response(202)

    wire = Wire(handler)
    with threads_end():
        with pytest.raises(UnreachableError, match=r"no answer within 0 s"):
            get_unless_aborted(wire.client, JOB_URL, CancelSignal(), timeout_s=0)
        release.set()
