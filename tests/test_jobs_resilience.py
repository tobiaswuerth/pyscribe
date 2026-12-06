"""The job queue when files are locked, the app crashed, or Abort comes while a job is starting."""

import logging
import os
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fake_core import PlainRunner, ScriptedJob, ScriptedRunner, started_manager, stored_run
from fakes import WAIT_S, wait_until

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Progress
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import CancelSignal, RunningJob
from pyscribe.storage.runs import RunStore, RunStoreError

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
LOCKED = "The process cannot access the file because it is being used by another process"
TRANSCRIPT = Transcript(utterances=(), model="tiny", language="de")


class _Store(RunStore):
    """A run store whose status writes fail while `failing(status)` says so."""

    def __init__(self, root: Path, failing: Callable[[JobStatus], bool]) -> None:
        super().__init__(root)
        self.failing = failing

    def save_status(self, run_id: str, status: JobStatus) -> None:
        if self.failing(status):
            raise PermissionError(LOCKED)
        super().save_status(run_id, status)


def _state(manager: JobManager, run_id: str) -> JobState:
    status = manager.status(run_id)
    assert status is not None
    return status.state


# A run whose status file is held by another program does not stop start-up ----------------------


def test_a_locked_status_file_does_not_stop_the_app_from_starting(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, stuck = stored_run(tmp_path, NOW)
    _, fine = stored_run(tmp_path, NOW + timedelta(seconds=5))
    for run_id in (stuck, fine):
        store.save_status(run_id, JobStatus(state=JobState.RUNNING, stage="Transcribing"))
    manager = JobManager(_Store(tmp_path, lambda s: s.state is JobState.FAILED), now=lambda: NOW)

    with caplog.at_level(logging.WARNING):
        manager.load_existing()  # raised PermissionError before

    assert _state(manager, stuck) is JobState.FAILED
    assert _state(manager, fine) is JobState.FAILED
    assert f"Could not save the recovered status of {stuck}" in caplog.text


# A job that finished but whose last status could not be written -----------------------------------


def test_a_finished_job_whose_status_cannot_be_written_is_done_now_and_after_a_restart(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    locked = _Store(tmp_path, lambda s: s.state is JobState.DONE)
    manager = started_manager(locked, NOW)
    events: list[EngineEvent] = [Progress("Mic", 0.5), Done(TRANSCRIPT)]
    try:
        with caplog.at_level(logging.WARNING):
            manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob(events)))
            assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert _state(manager, run_id) is JobState.DONE
    assert f"Could not save the status of {run_id}" in caplog.text
    assert "InvalidTransitionError" not in caplog.text
    assert "A done job cannot become failed" not in caplog.text
    assert store.load_transcript(run_id) == TRANSCRIPT.model_copy(update={"job_started_at": NOW})
    stored = store.load_status(run_id)
    assert stored is not None
    assert stored.state is JobState.RUNNING  # what the disk says: the write was refused

    restarted = JobManager(store, now=lambda: NOW)
    restarted.load_existing()

    done = restarted.status(run_id)
    assert done is not None
    assert done.state is JobState.DONE
    assert done.error is None
    assert store.load_status(run_id) == done  # and the disk is right again


def test_a_stale_running_status_next_to_an_older_transcript_is_still_a_failure(
    tmp_path: Path,
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    store.save_transcript(run_id, TRANSCRIPT)  # from an earlier transcription
    long_ago = (NOW - timedelta(days=1)).timestamp()
    for name in ("transcript.json", "transcript.txt"):
        os.utime(store.run_dir(run_id) / name, (long_ago, long_ago))
    store.save_status(run_id, JobStatus(state=JobState.RUNNING, started_at=NOW))
    manager = JobManager(store, now=lambda: NOW)

    manager.load_existing()

    assert _state(manager, run_id) is JobState.FAILED


def test_a_stale_queued_status_is_a_failure_even_with_a_transcript(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    store.save_transcript(run_id, TRANSCRIPT)
    store.save_status(run_id, JobStatus(state=JobState.QUEUED))
    manager = JobManager(store, now=lambda: NOW)

    manager.load_existing()

    assert _state(manager, run_id) is JobState.FAILED


# Abort while the job is starting ----------------------------------------------------------------


class _StartsSlowly(PlainRunner):
    """A runner whose start blocks (like an upload) until Abort interrupts it."""

    name = "slow"

    def __init__(self) -> None:
        self.starting = threading.Event()
        self.interrupted = threading.Event()

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del run_dir, info, options
        with cancel.on_set(self.interrupted.set):
            self.starting.set()
            assert self.interrupted.wait(WAIT_S), "Abort did not reach the runner"
        msg = "the upload was interrupted"
        raise ConnectionError(msg)


def test_abort_interrupts_a_job_that_is_still_starting(tmp_path: Path) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(RunStore(tmp_path), NOW)
    runner = _StartsSlowly()
    try:
        manager.enqueue(run_id, OPTIONS, runner)
        assert runner.starting.wait(WAIT_S)
        manager.cancel(run_id)
        assert manager.wait_finished(run_id, timeout=10)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.CANCELLED
    assert status.error is None
    assert RunStore(tmp_path).load_status(run_id) == status


def test_shutting_down_interrupts_a_job_that_is_still_starting(tmp_path: Path) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(RunStore(tmp_path), NOW)
    runner = _StartsSlowly()
    manager.enqueue(run_id, OPTIONS, runner)
    assert runner.starting.wait(WAIT_S)

    manager.shutdown(timeout=10)

    assert runner.interrupted.is_set()
    assert _state(manager, run_id) is JobState.CANCELLED


def test_abort_that_arrives_before_the_job_is_handed_over_stops_it_afterwards(
    tmp_path: Path,
) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(RunStore(tmp_path), NOW)
    job = ScriptedJob()

    class _AbortedWhileStarting(ScriptedRunner):
        def start(
            self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
        ) -> RunningJob:
            manager.cancel(run_id)
            return super().start(run_dir, info, options, cancel)

    try:
        manager.enqueue(run_id, OPTIONS, _AbortedWhileStarting(job))
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert job.finished
    assert _state(manager, run_id) is JobState.CANCELLED


def test_a_start_that_fails_without_abort_is_still_a_failure(tmp_path: Path) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(RunStore(tmp_path), NOW)
    runner = _StartsSlowly()
    runner.interrupted.set()  # the start ends at once and raises, nobody pressed Abort
    try:
        manager.enqueue(run_id, OPTIONS, runner)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error == "ConnectionError: the upload was interrupted"


# The cancel signal ------------------------------------------------------------------------------


def test_the_cancel_signal_calls_what_is_registered_once_and_only_while_registered() -> None:
    signal = CancelSignal()
    calls: list[str] = []

    with signal.on_set(lambda: calls.append("interrupt")):
        assert not signal.is_set()
        signal.set()
    signal.set()  # nothing is registered any more

    assert signal.is_set()
    assert calls == ["interrupt"]


def test_registering_with_a_signal_that_is_already_set_calls_at_once() -> None:
    signal = CancelSignal()
    signal.set()
    calls: list[str] = []

    with signal.on_set(lambda: calls.append("interrupt")):
        assert calls == ["interrupt"]
    assert signal.wait(0.0)


# A worker job that survives a crash of the app --------------------------------------------------


class _RemoteLikeJob(ScriptedJob):
    """Plays Done, then deletes itself on acknowledge like a remote job."""

    def __init__(self, store: RunStore, run_id: str, events: list[EngineEvent]) -> None:
        super().__init__(events, reference="http://worker.example/v1/jobs/run-1")
        self.store = store
        self.run_id = run_id
        self.transcript_saved_when_acknowledged = False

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
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert job.acknowledged
    assert job.transcript_saved_when_acknowledged
    assert _state(manager, run_id) is JobState.DONE
    assert store.load_status(run_id) == manager.status(run_id)
    status = manager.status(run_id)
    assert status is not None
    assert status.remote_job is None


class _UnstorableStore(RunStore):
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
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert not job.acknowledged
    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error is not None
    assert "PermissionError" in status.error
    assert status.remote_job == job.reference  # still on the worker: removed at the next start


class _AcknowledgeFails(ScriptedJob):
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
            assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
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
            )
        )
        manager.cancel(run_id)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()


class _Releasing(ScriptedRunner):
    """Remembers which orphans it was asked to release; `answers` says how each one goes."""

    def __init__(self, job: ScriptedJob, answers: dict[str, bool | Exception]) -> None:
        super().__init__(job)
        self.answers = answers
        self.asked: list[str] = []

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
    manager = JobManager(store, now=lambda: NOW)

    manager.load_existing()
    assert runner.asked == []  # start-up never waits for the network
    assert _state(manager, crashed) is JobState.FAILED
    manager.start()
    try:
        manager.enqueue(next_run, OPTIONS, runner)
        assert manager.wait_idle(timeout=WAIT_S)
        runner.job = ScriptedJob([Done(TRANSCRIPT)])
        manager.enqueue(crashed, OPTIONS, runner)  # transcribing the crashed run again
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert runner.asked == [reference]  # once
    assert RunStore(tmp_path).load_status(crashed) == manager.status(crashed)


def test_an_orphan_that_could_not_be_released_is_kept_for_the_next_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    broken = "http://worker.example/v1/jobs/run-1"
    foreign = "http://other-worker.example/v1/jobs/run-9"
    store, first = _crashed_with_a_job_on_the_worker(tmp_path, broken)
    _, second = stored_run(tmp_path, NOW + timedelta(seconds=5))
    store.save_status(second, JobStatus(state=JobState.RUNNING, started_at=NOW, remote_job=foreign))
    _, third = stored_run(tmp_path, NOW + timedelta(seconds=10))
    runner = _Releasing(
        ScriptedJob([Done(TRANSCRIPT)]),
        {broken: ConnectionError("worker offline"), foreign: False},
    )
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    manager.start()
    try:
        with caplog.at_level(logging.WARNING):
            manager.enqueue(third, OPTIONS, runner)
            assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert sorted(runner.asked) == sorted([broken, foreign])
    assert "Could not release the job " + broken in caplog.text
    statuses = RunStore(tmp_path)
    for run_id, reference in ((first, broken), (second, foreign)):
        stored = statuses.load_status(run_id)
        assert stored is not None
        assert stored.remote_job == reference


class _AbortedWhileReleasing(_Releasing):
    def __init__(self, job: ScriptedJob, answers: dict[str, bool | Exception]) -> None:
        super().__init__(job, answers)
        self.abort: Callable[[], None] = lambda: None

    def release(self, reference: str) -> bool:
        self.abort()  # the user presses Abort while the first orphan is released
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
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    manager.start()
    runner = _AbortedWhileReleasing(ScriptedJob(), dict.fromkeys(references, True))
    runner.abort = lambda: manager.cancel(next_run)
    try:
        manager.enqueue(next_run, OPTIONS, runner)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert len(runner.asked) == 1
    assert _state(manager, next_run) is JobState.CANCELLED


def test_an_orphan_of_a_run_that_is_gone_is_still_released(tmp_path: Path) -> None:
    reference = "http://worker.example/v1/jobs/run-1"
    store, crashed = _crashed_with_a_job_on_the_worker(tmp_path, reference)
    _, next_run = stored_run(tmp_path, NOW + timedelta(seconds=5))
    runner = _Releasing(ScriptedJob([Done(TRANSCRIPT)]), {reference: True})
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    manager.forget(crashed)  # the user deleted the run before the next job
    manager.start()
    try:
        manager.enqueue(next_run, OPTIONS, runner)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert runner.asked == [reference]
    assert manager.status(crashed) is None


class _VanishedRunStore(RunStore):
    """A store whose run folder is gone: every status write is refused with a RunStoreError."""

    def __init__(self, root: Path, vanished: str) -> None:
        super().__init__(root)
        self.vanished = vanished

    def save_status(self, run_id: str, status: JobStatus) -> None:
        if run_id == self.vanished and status.stage == "Starting":
            msg = f"Run {run_id} no longer exists (it was deleted); nothing was saved."
            raise RunStoreError(msg)
        super().save_status(run_id, status)


def test_a_run_that_vanished_fails_in_memory_and_the_queue_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _, vanished = stored_run(tmp_path, NOW)
    _, fine = stored_run(tmp_path, NOW + timedelta(seconds=5))
    manager = started_manager(_VanishedRunStore(tmp_path, vanished), NOW)
    try:
        with caplog.at_level(logging.ERROR):
            manager.enqueue(vanished, OPTIONS, ScriptedRunner(ScriptedJob()))
            assert manager.wait_finished(vanished, timeout=WAIT_S)
            manager.enqueue(fine, OPTIONS, ScriptedRunner(ScriptedJob([Done(TRANSCRIPT)])))
            assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert _state(manager, vanished) is JobState.FAILED
    assert _state(manager, fine) is JobState.DONE
    assert f"Transcription of {vanished} ended early" in caplog.text
