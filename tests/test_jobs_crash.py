"""A job on a remote worker that outlives a crash of the app.

The worker deletes it only once its transcript is saved, the run records it while it runs, and
what a crash left behind is released before the next job starts.
"""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, override

import pytest
from fake_core import ScriptedJob, ScriptedRunner, started_manager, stored_run
from fakes import FakeClock
from hang_guards import wait_until
from jobs_harness import LOCKED, state_of, wait_idle

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Progress
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote_job import RemoteError
from pyscribe.jobs.runners import CancelSignal, RunningJob
from pyscribe.storage.runs import RunStore

if TYPE_CHECKING:
    from collections.abc import Callable

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
TRANSCRIPT = Transcript(utterances=(), model="tiny", language="de")


class _RemoteLikeJob(ScriptedJob):
    def __init__(self, store: RunStore, run_id: str, events: list[EngineEvent]) -> None:
        super().__init__(events, reference="http://worker.example/v1/jobs/run-1")
        self.store = store
        self.run_id = run_id
        self.transcript_saved_when_acknowledged = False

    @override
    def acknowledge(self) -> None:
        self.transcript_saved_when_acknowledged = (
            self.store.load_transcript(self.run_id) is not None
        )
        self.reference = None
        super().acknowledge()


def test_the_job_is_acknowledged_only_after_the_transcript_is_saved(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    job = _RemoteLikeJob(store, run_id, [Progress("Mic", 0.5), Done(TRANSCRIPT)])
    manager = started_manager(store, NOW)
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(job))
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert job.acknowledged
    assert job.transcript_saved_when_acknowledged
    assert state_of(manager, run_id) is JobState.DONE
    assert store.load_status(run_id) == manager.watch.status(run_id)
    status = manager.watch.status(run_id)
    assert status is not None
    assert status.remote_job is None


class _UnstorableStore(RunStore):
    @override
    def save_transcript(self, run_id: str, transcript: Transcript) -> None:
        del run_id, transcript
        raise PermissionError(LOCKED)


def test_a_transcript_that_cannot_be_saved_is_not_acknowledged_and_fails_the_job(
    tmp_path: Path,
) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    store = _UnstorableStore(tmp_path)
    job = _RemoteLikeJob(store, run_id, [Done(TRANSCRIPT)])
    manager = started_manager(store, NOW)
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(job))
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert not job.acknowledged
    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error is not None
    assert "PermissionError" in status.error
    assert status.remote_job == job.reference


class _AcknowledgeFails(ScriptedJob):
    @override
    def acknowledge(self) -> None:
        msg = "the worker went away"
        raise ConnectionError(msg)


def test_a_failed_acknowledgement_does_not_fail_a_saved_transcript(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    job = _AcknowledgeFails([Done(TRANSCRIPT)], reference="http://worker.example/v1/jobs/run-1")
    manager = started_manager(store, NOW)
    try:
        with caplog.at_level(logging.WARNING):
            manager.enqueue(run_id, OPTIONS, ScriptedRunner(job))
            wait_idle(manager)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.DONE
    assert status.remote_job == "http://worker.example/v1/jobs/run-1"
    assert "Could not delete the finished job" in caplog.text
    assert store.load_transcript(run_id) == TRANSCRIPT.model_copy(update={"job_started_at": NOW})


def test_a_running_remote_job_is_recorded_with_the_run(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    job = ScriptedJob(reference="http://worker.example/v1/jobs/run-1")
    manager = started_manager(store, NOW)
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(job))
        wait_until(
            lambda: (
                (s := store.load_status(run_id)) is not None
                and s.remote_job == "http://worker.example/v1/jobs/run-1"
            ),
            what="the job to store its remote address",
        )
        manager.cancel(run_id)
        wait_idle(manager)
    finally:
        manager.shutdown()


class _Releasing(ScriptedRunner):
    def __init__(self, job: ScriptedJob, answers: dict[str, bool | Exception]) -> None:
        super().__init__(job)
        self.answers = answers
        self.asked: list[str] = []
        self.asked_at_each_start: list[list[str]] = []

    @override
    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        self.asked_at_each_start.append(list(self.asked))
        return super().start(run_dir, info, options, cancel)

    @override
    def release(self, reference: str) -> bool:
        self.asked.append(reference)
        answer = self.answers[reference]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _crashed_with_a_job_on_the_worker(tmp_path: Path, reference: str) -> tuple[RunStore, str]:
    store, run_id = stored_run(tmp_path, NOW)
    store.save_status(
        run_id, JobStatus(state=JobState.RUNNING, started_at=NOW, remote_job=reference)
    )
    return store, run_id


def test_a_worker_job_left_by_a_crashed_app_is_released_before_the_next_job_starts(
    tmp_path: Path,
) -> None:
    reference = "http://worker.example/v1/jobs/run-1"
    store, crashed = _crashed_with_a_job_on_the_worker(tmp_path, reference)
    _, next_run = stored_run(tmp_path, NOW + timedelta(seconds=5))
    runner = _Releasing(ScriptedJob([Done(TRANSCRIPT)]), {reference: True})
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)

    manager.load_existing()
    assert runner.asked == []  # start-up never waits for the network
    assert state_of(manager, crashed) is JobState.FAILED
    manager.start()
    try:
        manager.enqueue(next_run, OPTIONS, runner)
        wait_idle(manager)
        runner.job = ScriptedJob([Done(TRANSCRIPT)])
        manager.enqueue(crashed, OPTIONS, runner)
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert runner.asked == [reference]
    assert runner.asked_at_each_start == [[reference], [reference]]
    assert RunStore(tmp_path).load_status(crashed) == manager.watch.status(crashed)


@pytest.mark.parametrize(
    ("error", "traced"), [(RemoteError("worker offline"), False), (ValueError("a bug"), True)]
)
def test_an_orphan_that_could_not_be_released_is_kept_for_the_next_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception, *, traced: bool
) -> None:
    broken = "http://worker.example/v1/jobs/run-1"
    foreign = "http://other-worker.example/v1/jobs/run-9"
    store, first = _crashed_with_a_job_on_the_worker(tmp_path, broken)
    _, second = stored_run(tmp_path, NOW + timedelta(seconds=5))
    store.save_status(second, JobStatus(state=JobState.RUNNING, started_at=NOW, remote_job=foreign))
    _, third = stored_run(tmp_path, NOW + timedelta(seconds=10))
    runner = _Releasing(
        ScriptedJob([Done(TRANSCRIPT)]),
        {broken: error, foreign: False},
    )
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing()
    manager.start()
    try:
        with caplog.at_level(logging.WARNING):
            manager.enqueue(third, OPTIONS, runner)
            wait_idle(manager)
    finally:
        manager.shutdown()

    assert sorted(runner.asked) == sorted([broken, foreign])
    [record] = [r for r in caplog.records if f"Could not release the job {broken}" in r.message]
    assert (record.exc_info is not None) is traced
    assert str(error) in caplog.text
    statuses = RunStore(tmp_path)
    for run_id, reference in ((first, broken), (second, foreign)):
        stored = statuses.load_status(run_id)
        assert stored is not None
        assert stored.remote_job == reference


class _AbortedWhileReleasing(_Releasing):
    def __init__(self, job: ScriptedJob, answers: dict[str, bool | Exception]) -> None:
        super().__init__(job, answers)
        self.abort: Callable[[], None] = lambda: None

    @override
    def release(self, reference: str) -> bool:
        self.abort()
        return super().release(reference)


def test_abort_is_not_held_up_by_releasing_orphans(tmp_path: Path) -> None:
    references = [f"http://worker.example/v1/jobs/run-{n}" for n in range(3)]
    store, _ = _crashed_with_a_job_on_the_worker(tmp_path, references[0])
    for n, reference in enumerate(references[1:], start=1):
        _, other = stored_run(tmp_path, NOW + timedelta(seconds=n))
        store.save_status(
            other, JobStatus(state=JobState.RUNNING, started_at=NOW, remote_job=reference)
        )
    _, next_run = stored_run(tmp_path, NOW + timedelta(seconds=10))
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing()
    manager.start()
    runner = _AbortedWhileReleasing(ScriptedJob(), dict.fromkeys(references, True))
    runner.abort = lambda: manager.cancel(next_run)
    try:
        manager.enqueue(next_run, OPTIONS, runner)
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert len(runner.asked) == 1
    assert state_of(manager, next_run) is JobState.CANCELLED


def test_an_orphan_of_a_run_that_is_gone_is_still_released(tmp_path: Path) -> None:
    reference = "http://worker.example/v1/jobs/run-1"
    store, crashed = _crashed_with_a_job_on_the_worker(tmp_path, reference)
    _, next_run = stored_run(tmp_path, NOW + timedelta(seconds=5))
    runner = _Releasing(ScriptedJob([Done(TRANSCRIPT)]), {reference: True})
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing()
    manager.forget(crashed)
    manager.start()
    try:
        manager.enqueue(next_run, OPTIONS, runner)
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert runner.asked == [reference]
    assert manager.watch.status(crashed) is None
