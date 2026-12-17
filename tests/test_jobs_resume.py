"""A job the app's crash or an outage left on the worker is followed again, not thrown away."""

import logging
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import override

import httpx2
import pytest
from fake_core import ResumingRunner, ScriptedJob, stored_run
from fakes import FakeClock
from jobs_harness import wait_idle
from remote_harness import FAST, Wire, status_answer, unreachable
from worker_harness import AUTH, Worker, echo_worker

from pyscribe.domain.file_names import RECOGNITION_FILE
from pyscribe.domain.jobs import RESTARTED_BY_APP, JobState, JobStatus
from pyscribe.domain.transcript import Transcript, Utterance, Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, Failed, Progress, Recognized
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RESUME_OUTAGE_S, RemoteRunner
from pyscribe.jobs.runners import CancelSignal, Resuming, RunningJob
from pyscribe.jobs.workers import worker_runner
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import TranscriptionSettings

NOW = datetime(2026, 12, 11, 15, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
WORKER = "http://testserver"
SAID = Transcript(
    utterances=(Utterance(start=0, end=1, speaker="Speaker 1", text="Grüezi"),),
    model=OPTIONS.model,
    language="de",
)


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[Worker]:
    with echo_worker(tmp_path / "worker") as running:
        yield running


def _app_run(root: Path) -> tuple[RunStore, str]:
    store, run_id = stored_run(root, NOW)
    (store.folders.run_dir(run_id) / "01-mic.flac").write_bytes(b"recorded sound")
    return store, run_id


def _left_on_the_worker(
    store: RunStore, run_id: str, reference: str, state: JobState = JobState.RUNNING
) -> None:
    status = JobStatus(state=state, started_at=NOW, model=OPTIONS.model, remote_job=reference)
    store.save_status(run_id, status)


def _restarted(store: RunStore, runner: Resuming | None) -> JobStatus:
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing(runner)
    manager.start()
    try:
        wait_idle(manager)
    finally:
        manager.shutdown()
    saved = store.load_status(store.listing.runs()[0].id)
    assert saved is not None
    return saved


def test_a_transcript_the_worker_finished_while_the_app_was_down_is_fetched(
    worker: Worker, tmp_path: Path
) -> None:
    store, run_id = _app_run(tmp_path / "app")
    runner = RemoteRunner(WORKER, AUTH, client=worker.client, timing=FAST)
    uploaded = runner.start(
        store.folders.run_dir(run_id), store.load_info(run_id), OPTIONS, CancelSignal()
    )
    assert uploaded.reference is not None
    _left_on_the_worker(store, run_id, uploaded.reference)
    wait_idle(worker.manager)

    status = _restarted(store, runner)

    assert status.state is JobState.DONE
    assert status.remote_job is None
    transcript = store.load_transcript(run_id)
    assert transcript is not None
    assert transcript.utterances[0].text.startswith("Hallo aus")
    assert list(worker.store.folders.root.iterdir()) == []


def test_a_job_the_worker_no_longer_knows_fails_once_and_is_not_asked_for_again(
    worker: Worker, tmp_path: Path
) -> None:
    store, run_id = _app_run(tmp_path / "app")
    runner = RemoteRunner(WORKER, AUTH, client=worker.client, timing=FAST)
    _left_on_the_worker(store, run_id, f"{WORKER}/v1/jobs/gone-long-ago")

    first = _restarted(store, runner)
    second = _restarted(store, runner)

    assert first.state is JobState.FAILED
    assert first.error is not None
    assert "no longer knows this job" in first.error
    assert first.remote_job is None
    assert second == first


def test_a_transcript_this_app_cannot_read_stays_on_the_worker_for_the_next_start(
    tmp_path: Path,
) -> None:
    store, run_id = _app_run(tmp_path / "app")
    reference = f"{WORKER}/v1/jobs/run-7"
    _left_on_the_worker(store, run_id, reference)

    def newer_worker(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/transcript"):
            return httpx2.Response(200, json={"utterances": "in a newer format"})
        return status_answer(JobState.DONE)

    wire = Wire(newer_worker)
    runner = RemoteRunner(WORKER, AUTH, client=lambda: wire.client, timing=FAST)

    status = _restarted(store, runner)

    assert status.state is JobState.FAILED
    assert status.remote_job == reference
    assert all(not sent.startswith(("DELETE", "POST")) for sent in wire.sent)


def test_a_worker_that_cannot_be_reached_is_not_waited_for_long_after_a_restart() -> None:
    readings = iter(range(0, 1000, 5))
    timing = replace(FAST, clock=lambda: float(next(readings)))
    wire = Wire(unreachable)
    runner = RemoteRunner(WORKER, AUTH, client=lambda: wire.client, timing=timing)
    reference = f"{WORKER}/v1/jobs/run-7"
    job = runner.resume(reference, CancelSignal())

    events = [job.poll(0.0) for _ in range(5)]

    failed = [e for e in events if isinstance(e, Failed)]
    assert failed == [
        Failed(f"Lost the remote worker for {RESUME_OUTAGE_S:.0f} s: connection refused")
    ]
    assert timing.outage_limit_s > RESUME_OUTAGE_S
    assert job.reference == reference


def test_a_job_on_another_worker_is_left_for_that_worker(tmp_path: Path) -> None:
    store, run_id = _app_run(tmp_path / "app")
    elsewhere = "http://other.example/v1/jobs/run-7"
    _left_on_the_worker(store, run_id, elsewhere)

    status = _restarted(store, RemoteRunner(WORKER, AUTH))

    assert status.state is JobState.FAILED
    assert status.error == RESTARTED_BY_APP
    assert status.remote_job == elsewhere


def test_without_a_worker_to_ask_a_job_left_on_one_stays_failed(tmp_path: Path) -> None:
    store, run_id = _app_run(tmp_path / "app")
    _left_on_the_worker(store, run_id, f"{WORKER}/v1/jobs/run-7")

    status = _restarted(store, None)

    assert status.state is JobState.FAILED
    assert status.remote_job == f"{WORKER}/v1/jobs/run-7"


def test_a_cancelled_job_left_on_the_worker_is_not_followed_again(tmp_path: Path) -> None:
    store, run_id = _app_run(tmp_path / "app")
    reference = f"{WORKER}/v1/jobs/run-7"
    _left_on_the_worker(store, run_id, reference, JobState.CANCELLED)
    runner = ResumingRunner(ScriptedJob([Done(SAID)], reference=reference), WORKER)

    status = _restarted(store, runner)

    assert status.state is JobState.CANCELLED
    assert runner.resumed == []


def test_a_job_still_running_on_the_worker_shows_its_progress_and_finishes(
    tmp_path: Path,
) -> None:
    store, run_id = _app_run(tmp_path / "app")
    reference = f"{WORKER}/v1/jobs/run-7"
    _left_on_the_worker(store, run_id, reference)
    job = ScriptedJob(
        [Progress("Finding speakers (remote)", 0.8, 0.5), Done(SAID)], reference=reference
    )
    runner = ResumingRunner(job, WORKER)

    status = _restarted(store, runner)

    assert runner.resumed == [reference]
    assert status.state is JobState.DONE
    assert status.backend == "scripted"
    assert job.acknowledged
    assert store.load_transcript(run_id) == SAID.model_copy(update={"job_started_at": NOW})


def test_words_a_job_followed_again_reports_are_not_kept(tmp_path: Path) -> None:
    store, run_id = _app_run(tmp_path / "app")
    reference = f"{WORKER}/v1/jobs/run-7"
    _left_on_the_worker(store, run_id, reference)
    words = (Word(start=0.0, end=1.0, text="Grüezi"),)
    job = ScriptedJob([Recognized(words), Done(SAID)], reference=reference)

    status = _restarted(store, ResumingRunner(job, WORKER))

    assert status.state is JobState.DONE
    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()


def test_the_worker_the_settings_send_to_is_asked_for_its_own_jobs_only() -> None:
    settings = TranscriptionSettings(
        backend="remote", remote_url="http://worker.example:8765", remote_token=AUTH
    )

    runner = worker_runner(settings)

    assert runner is not None
    assert runner.owns("http://worker.example:8765/v1/jobs/run-7")
    assert not runner.owns("http://other.example:8765/v1/jobs/run-7")


def test_a_job_address_no_worker_hands_out_is_not_the_workers() -> None:
    runner = RemoteRunner(WORKER, AUTH)

    assert runner.owns(f"{WORKER}/v1/jobs/{'7' * 64}")
    assert not runner.owns(f"{WORKER}/v1/jobs/{'7' * 65}")
    assert not runner.owns(f"{WORKER}/v1/jobs/")


@pytest.mark.parametrize(
    "settings",
    [
        TranscriptionSettings(remote_url="http://worker.example:8765"),
        TranscriptionSettings(backend="remote"),
    ],
)
def test_settings_that_send_to_no_worker_follow_no_jobs_again_and_say_nothing(
    settings: TranscriptionSettings, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        runner = worker_runner(settings)

    assert runner is None
    assert caplog.records == []


def test_a_worker_address_the_settings_got_wrong_does_not_stop_the_app(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = TranscriptionSettings(backend="remote", remote_url="worker.example:8765")

    with caplog.at_level(logging.WARNING):
        runner = worker_runner(settings)

    assert runner is None
    assert "must start with http://" in caplog.text


class _Releasing(ResumingRunner):
    def __init__(self, job: RunningJob) -> None:
        super().__init__(job, WORKER)
        self.released: list[str] = []

    @override
    def release(self, reference: str) -> bool:
        self.released.append(reference)
        return True


def test_a_resumed_job_cancelled_before_it_runs_is_released_on_the_worker(tmp_path: Path) -> None:
    store, run_id = _app_run(tmp_path / "app")
    reference = f"{WORKER}/v1/jobs/left-behind"
    _left_on_the_worker(store, run_id, reference)
    _, next_run = stored_run(tmp_path / "app", NOW + timedelta(minutes=1))
    runner = _Releasing(ScriptedJob([Done(SAID)]))
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing(runner)

    manager.cancel(run_id)
    manager.start()
    try:
        manager.enqueue(next_run, OPTIONS, runner)
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert runner.resumed == []
    assert runner.released == [reference]
    cancelled = store.load_status(run_id)
    assert cancelled is not None
    assert (cancelled.state, cancelled.remote_job) == (JobState.CANCELLED, None)
