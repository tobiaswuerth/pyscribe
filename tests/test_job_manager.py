from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fake_core import PlainJob, PlainRunner
from fakes import WAIT_S, frequent_thread_switches, wait_until

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Failed
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import CancelSignal, LocalRunner, RunningJob
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
ECHO = LocalRunner("engine_targets:echo")
BOOM = LocalRunner("engine_targets:boom")
HANG = LocalRunner("engine_targets:hang")


TRACK = TrackInfo(
    file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
)


def _info(run_id: str) -> RunInfo:
    return RunInfo(
        id=run_id, created=NOW, duration_s=1, state=RecordingState.COMPLETE, tracks=(TRACK,)
    )


def _store_with_run(tmp_path: Path) -> tuple[RunStore, str]:
    store = RunStore(tmp_path)
    run_id, path = store.create_run_dir(NOW)
    (path / TRACK.file).write_bytes(b"")
    store.save_info(_info(run_id))
    return store, run_id


def _manager(store: RunStore) -> JobManager:
    manager = JobManager(store, now=lambda: NOW)
    manager.start()
    return manager


def test_job_runs_and_saves_transcript(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, ECHO)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.DONE
    assert status.backend == "local"
    assert store.load_status(run_id) == status
    transcript = store.load_transcript(run_id)
    assert transcript is not None
    assert transcript.utterances[0].speaker == "Speaker 1"


def test_failure_is_recorded_with_its_message(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, BOOM)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error == "RuntimeError: Grafikkarte überhitzt"
    assert store.load_transcript(run_id) is None


def test_running_job_can_be_aborted(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, HANG)
        wait_until(
            lambda: (s := manager.status(run_id)) is not None and s.stage == "Hanging", WAIT_S
        )
        manager.cancel(run_id)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.CANCELLED


def test_queued_job_is_cancelled_without_running(tmp_path: Path) -> None:
    store, first = _store_with_run(tmp_path)
    _, second = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(first, OPTIONS, HANG)
        manager.enqueue(second, OPTIONS, HANG)
        manager.cancel(second)
        second_status = manager.status(second)
        assert second_status is not None
        assert second_status.state is JobState.CANCELLED
        manager.cancel(first)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()


def test_cannot_enqueue_twice(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, HANG)
        with pytest.raises(InvalidTransitionError):
            manager.enqueue(run_id, OPTIONS, HANG)
        manager.cancel(run_id)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()


def test_finished_job_can_be_restarted(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, ECHO)
        assert manager.wait_idle(timeout=WAIT_S)
        manager.enqueue(run_id, TranscriptionOptions(model="parakeet-cpu"), ECHO)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert (status.state, status.model) == (JobState.DONE, "parakeet-cpu")


def test_unfinished_jobs_are_failed_after_restart(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    store.save_status(run_id, JobStatus(state=JobState.RUNNING, stage="Transcribing Mic"))

    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert store.load_status(run_id) == status


def test_start_failure_fails_the_job(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)

    class Broken(PlainRunner):
        @property
        def name(self) -> str:
            return "broken"

        def start(
            self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
        ) -> RunningJob:
            del run_dir, info, options, cancel
            msg = "worker offline"
            raise ConnectionError(msg)

    manager = JobManager(store, now=lambda: NOW)
    manager.start()
    try:
        manager.enqueue(run_id, OPTIONS, Broken())
        assert manager.wait_idle(timeout=10)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.error == "ConnectionError: worker offline"


class _JobThatBreaksWhilePolled(PlainJob):
    finished = False

    def poll(self, timeout: float) -> None:
        del timeout
        msg = "connection reset while fetching the transcript"
        raise OSError(msg)

    def cancel(self) -> None:
        self.finished = True


class _RunnerOfBrokenJobs(PlainRunner):
    @property
    def name(self) -> str:
        return "flaky"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del run_dir, info, options, cancel
        return _JobThatBreaksWhilePolled()


def test_error_while_following_a_job_fails_it_and_the_queue_keeps_working(tmp_path: Path) -> None:
    store, first = _store_with_run(tmp_path)
    _, second = _store_with_run(tmp_path)
    manager = JobManager(store, now=lambda: NOW)
    manager.start()
    try:
        manager.enqueue(first, OPTIONS, _RunnerOfBrokenJobs())
        manager.enqueue(second, OPTIONS, ECHO)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    broken, fine = manager.status(first), manager.status(second)
    assert broken is not None
    assert broken.state is JobState.FAILED
    assert broken.error == "OSError: connection reset while fetching the transcript"
    assert fine is not None
    assert fine.state is JobState.DONE


class _InstantJob(PlainJob):
    finished = False

    def poll(self, timeout: float) -> Failed:
        del timeout
        self.finished = True
        return Failed("finished at once")

    def cancel(self) -> None:
        self.finished = True


class _InstantRunner(PlainRunner):
    @property
    def name(self) -> str:
        return "instant"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del run_dir, info, options, cancel
        return _InstantJob()


class _MemoryStore(RunStore):
    """Keeps the statuses the manager saves in memory, so a stress test times the manager.

    A RunStore flushes every status to the disk: on CI runners the few hundred of the race below
    took longer than a test may run.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.saved: dict[str, JobStatus] = {}

    def save_status(self, run_id: str, status: JobStatus) -> None:
        self.saved[run_id] = status

    def load_info(self, run_id: str) -> RunInfo:
        return _info(run_id)


def test_cancel_racing_the_worker_never_errors(tmp_path: Path) -> None:
    store = _MemoryStore(tmp_path / "never-written")
    run_ids = [f"2026-11-26_12-00-00-{n}" for n in range(2, 152)]
    manager = JobManager(store, now=lambda: NOW)
    manager.start()
    try:
        with frequent_thread_switches():
            for run_id in run_ids:
                manager.enqueue(run_id, OPTIONS, _InstantRunner())
                manager.cancel(run_id)  # the worker may be picking this very job up right now
        assert manager.wait_idle(timeout=10)
    finally:
        manager.shutdown()

    assert all((s := manager.status(r)) is not None and s.state in FINISHED for r in run_ids)
    assert store.saved == manager.statuses()  # the last status saved is the one reported
    assert not store.root.exists()  # the disk would make the run time depend on the runner


class _Store(RunStore):
    """A run store whose status writes fail while `failing(status)` says so."""

    def __init__(self, root: Path, failing: Callable[[JobStatus], bool]) -> None:
        super().__init__(root)
        self.failing = failing

    def save_status(self, run_id: str, status: JobStatus) -> None:
        if self.failing(status):
            msg = "The process cannot access the file because it is being used by another process"
            raise PermissionError(msg)
        super().save_status(run_id, status)


def test_progress_that_cannot_be_saved_does_not_fail_the_job(tmp_path: Path) -> None:
    _, run_id = _store_with_run(tmp_path)
    store = _Store(tmp_path, lambda s: s.state is JobState.RUNNING and s.progress > 0)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, ECHO)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.DONE
    assert store.load_status(run_id) == status


def test_enqueue_that_cannot_be_saved_changes_nothing(tmp_path: Path) -> None:
    _, run_id = _store_with_run(tmp_path)
    full = [True]
    store = _Store(tmp_path, lambda _: full[0])
    manager = _manager(store)
    try:
        with pytest.raises(PermissionError):
            manager.enqueue(run_id, OPTIONS, ECHO)
        assert manager.status(run_id) is None
        assert not manager.busy
        full[0] = False
        manager.enqueue(run_id, OPTIONS, ECHO)  # works once the file is free again
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.DONE


def test_job_whose_start_cannot_be_saved_fails_and_the_queue_goes_on(tmp_path: Path) -> None:
    _, first = _store_with_run(tmp_path)
    _, second = _store_with_run(tmp_path)
    broken = [first]
    store = _Store(tmp_path, lambda s: bool(broken) and s.stage == "Starting")
    manager = _manager(store)
    try:
        manager.enqueue(first, OPTIONS, ECHO)
        assert manager.wait_finished(first, timeout=WAIT_S)
        broken.clear()
        manager.enqueue(second, OPTIONS, ECHO)
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    failed, done = manager.status(first), manager.status(second)
    assert failed is not None
    assert failed.state is JobState.FAILED
    assert failed.error is not None
    assert "PermissionError" in failed.error
    assert done is not None
    assert done.state is JobState.DONE


def test_unreadable_status_file_fails_only_that_run(tmp_path: Path) -> None:
    store, broken = _store_with_run(tmp_path)
    _, fine = _store_with_run(tmp_path)
    store.save_status(fine, JobStatus(state=JobState.DONE))
    (store.run_dir(broken) / "transcription.json").write_text("{not json", encoding="utf-8")

    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    status = manager.status(broken)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error is not None
    assert "transcription.json" in status.error
    assert manager.status(fine) == JobStatus(state=JobState.DONE)


class _JobThatCannotBeStopped(_JobThatBreaksWhilePolled):
    def cancel(self) -> None:
        msg = "the worker went away"
        raise ConnectionError(msg)


class _RunnerOfUnstoppableJobs(_RunnerOfBrokenJobs):
    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del run_dir, info, options, cancel
        return _JobThatCannotBeStopped()


def test_job_that_breaks_and_cannot_be_stopped_still_fails(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, _RunnerOfUnstoppableJobs())
        assert manager.wait_idle(timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error == "OSError: connection reset while fetching the transcript"


def test_a_local_runner_owns_no_references() -> None:
    assert ECHO.release("http://worker.example/v1/jobs/run-1") is False
