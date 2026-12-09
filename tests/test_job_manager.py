from datetime import UTC, datetime
from pathlib import Path
from typing import override

import pytest
from fake_core import PlainJob, PlainRunner
from fakes import WAIT_S, frequent_thread_switches, wait_until
from jobs_harness import wait_idle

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
    run_id, path = store.folders.create(NOW)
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
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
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
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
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
            lambda: (s := manager.watch.status(run_id)) is not None and s.stage == "Hanging", WAIT_S
        )
        manager.cancel(run_id)
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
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
        second_status = manager.watch.status(second)
        assert second_status is not None
        assert second_status.state is JobState.CANCELLED
        manager.cancel(first)
        assert wait_idle(manager, timeout=WAIT_S)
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
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()


def test_finished_job_can_be_restarted(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, ECHO)
        assert wait_idle(manager, timeout=WAIT_S)
        manager.enqueue(run_id, TranscriptionOptions(model="parakeet-cpu"), ECHO)
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert (status.state, status.model) == (JobState.DONE, "parakeet-cpu")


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
        assert wait_idle(manager, timeout=10)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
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
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    broken, fine = manager.watch.status(first), manager.watch.status(second)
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

    @override
    def save_status(self, run_id: str, status: JobStatus) -> None:
        self.saved[run_id] = status

    @override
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
        assert wait_idle(manager, timeout=10)
    finally:
        manager.shutdown()

    assert all((s := manager.watch.status(r)) is not None and s.state in FINISHED for r in run_ids)
    assert store.saved == manager.watch.statuses()  # the last status saved is the one reported
    assert not store.folders.root.exists()  # the disk would make the run time depend on the runner


class _JobThatCannotBeStopped(_JobThatBreaksWhilePolled):
    @override
    def cancel(self) -> None:
        msg = "the worker went away"
        raise ConnectionError(msg)


class _RunnerOfUnstoppableJobs(_RunnerOfBrokenJobs):
    @override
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
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error == "OSError: connection reset while fetching the transcript"


def test_a_local_runner_owns_no_references() -> None:
    assert ECHO.release("http://worker.example/v1/jobs/run-1") is False
