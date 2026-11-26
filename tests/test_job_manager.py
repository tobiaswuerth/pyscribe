from datetime import UTC, datetime
from pathlib import Path

import pytest
from fakes import wait_until

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner, RunningJob
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
ECHO = LocalRunner("engine_targets:echo")
BOOM = LocalRunner("engine_targets:boom")
HANG = LocalRunner("engine_targets:hang")


def _store_with_run(tmp_path: Path) -> tuple[RunStore, str]:
    store = RunStore(tmp_path)
    run_id, path = store.create_run_dir(NOW)
    (path / "01-mic.flac").write_bytes(b"")
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
    )
    store.save_info(
        RunInfo(
            id=run_id, created=NOW, duration_s=1, state=RecordingState.COMPLETE, tracks=(track,)
        )
    )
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
        assert manager.wait_idle(timeout=60)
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
        assert manager.wait_idle(timeout=60)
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
        wait_until(lambda: (s := manager.status(run_id)) is not None and s.stage == "Hanging", 60)
        manager.cancel(run_id)
        assert manager.wait_idle(timeout=30)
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
        assert manager.wait_idle(timeout=30)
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
        assert manager.wait_idle(timeout=30)
    finally:
        manager.shutdown()


def test_finished_job_can_be_restarted(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    manager = _manager(store)
    try:
        manager.enqueue(run_id, OPTIONS, ECHO)
        assert manager.wait_idle(timeout=60)
        manager.enqueue(run_id, TranscriptionOptions(model="parakeet-cpu"), ECHO)
        assert manager.wait_idle(timeout=60)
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

    class Broken:
        @property
        def name(self) -> str:
            return "broken"

        def start(self, run_dir: Path, info: RunInfo, options: TranscriptionOptions) -> RunningJob:
            del run_dir, info, options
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
