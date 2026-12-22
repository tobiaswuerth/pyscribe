import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import override

import pytest
from fake_core import (
    PlainJob,
    PlainRunner,
    ScriptedJob,
    ScriptedRunner,
    one_track_info,
    stored_run,
)
from fakes import FakeClock, frequent_thread_switches
from hang_guards import wait_until
from jobs_harness import EngineRunners, wait_idle

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Failed
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import CancelSignal, RunningJob
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()


def _manager(store: RunStore) -> JobManager:
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.start()
    return manager


def test_job_runs_and_saves_transcript(tmp_path: Path, engine_runners: EngineRunners) -> None:
    echo = engine_runners("echo")
    store, run_id = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, echo)
        wait_idle(manager)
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


def test_failure_is_recorded_with_its_message(
    tmp_path: Path, engine_runners: EngineRunners
) -> None:
    boom = engine_runners("boom")
    store, run_id = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, boom)
        wait_idle(manager)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error == "RuntimeError: Grafikkarte überhitzt"
    assert store.load_transcript(run_id) is None


def test_a_failed_transcription_is_logged_with_the_engines_traceback(
    tmp_path: Path, engine_runners: EngineRunners, caplog: pytest.LogCaptureFixture
) -> None:
    boom = engine_runners("boom")
    store, run_id = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        with caplog.at_level(logging.ERROR, logger="pyscribe.jobs"):
            manager.enqueue(run_id, OPTIONS, boom)
            wait_idle(manager)
    finally:
        manager.shutdown()

    [record] = caplog.records
    assert record.getMessage().startswith(
        f"Transcription of {run_id} failed: RuntimeError: Grafikkarte überhitzt\n"
        "Traceback (most recent call last):"
    )
    assert ", in boom\n" in record.getMessage()
    assert record.getMessage().endswith("\nRuntimeError: Grafikkarte überhitzt")


def test_running_job_can_be_aborted(tmp_path: Path, engine_runners: EngineRunners) -> None:
    hang = engine_runners("hang")
    store, run_id = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, hang)
        wait_until(
            lambda: (s := manager.watch.status(run_id)) is not None and s.stage == "Hanging",
            what="the job to reach its hanging stage",
        )
        manager.cancel(run_id)
        wait_idle(manager)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.CANCELLED


class _Noting(ScriptedRunner):
    def __init__(self) -> None:
        super().__init__(ScriptedJob())
        self.started: list[str] = []

    @override
    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        self.started.append(info.id)
        return super().start(run_dir, info, options, cancel)


def test_queued_job_is_cancelled_without_running(tmp_path: Path) -> None:
    runner = _Noting()
    store, first = stored_run(tmp_path, NOW)
    _, second = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        manager.enqueue(first, OPTIONS, runner)
        wait_until(lambda: runner.started == [first], what="the first job to start")
        manager.enqueue(second, OPTIONS, runner)
        manager.cancel(second)
        second_status = manager.watch.status(second)
        assert second_status is not None
        assert second_status.state is JobState.CANCELLED
        manager.cancel(first)
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert runner.started == [first]


def test_cannot_enqueue_twice(tmp_path: Path, engine_runners: EngineRunners) -> None:
    hang = engine_runners("hang")
    store, run_id = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, hang)
        with pytest.raises(InvalidTransitionError):
            manager.enqueue(run_id, OPTIONS, hang)
        manager.cancel(run_id)
        wait_idle(manager)
    finally:
        manager.shutdown()


def test_finished_job_can_be_restarted(tmp_path: Path, engine_runners: EngineRunners) -> None:
    echo = engine_runners("echo")
    store, run_id = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, echo)
        wait_idle(manager)
        manager.enqueue(run_id, TranscriptionOptions(model="parakeet-cpu"), echo)
        wait_idle(manager)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert (status.state, status.model) == (JobState.DONE, "parakeet-cpu")


def test_start_failure_fails_the_job(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)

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

    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.start()
    try:
        manager.enqueue(run_id, OPTIONS, Broken())
        wait_idle(manager)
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


def test_error_while_following_a_job_fails_it_and_the_queue_keeps_working(
    tmp_path: Path, engine_runners: EngineRunners
) -> None:
    echo = engine_runners("echo")
    store, first = stored_run(tmp_path, NOW)
    _, second = stored_run(tmp_path, NOW)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.start()
    try:
        manager.enqueue(first, OPTIONS, _RunnerOfBrokenJobs())
        manager.enqueue(second, OPTIONS, echo)
        wait_idle(manager)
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
        return one_track_info(run_id, NOW)


def test_cancel_racing_the_worker_never_errors(tmp_path: Path) -> None:
    store = _MemoryStore(tmp_path / "never-written")
    run_ids = [f"2026-11-26_12-00-00-{n}" for n in range(2, 152)]
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.start()
    try:
        with frequent_thread_switches():
            for run_id in run_ids:
                manager.enqueue(run_id, OPTIONS, _InstantRunner())
                manager.cancel(run_id)  # the worker may be picking this very job up right now
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert all((s := manager.watch.status(r)) is not None and s.state in FINISHED for r in run_ids)
    assert store.saved == manager.watch.statuses()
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
    store, run_id = stored_run(tmp_path, NOW)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, _RunnerOfUnstoppableJobs())
        wait_idle(manager)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error == "OSError: connection reset while fetching the transcript"


def test_a_local_runner_owns_no_references(engine_runners: EngineRunners) -> None:
    echo = engine_runners("echo")
    assert echo.release("http://worker.example/v1/jobs/run-1") is False
