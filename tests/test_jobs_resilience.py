"""The job queue when status files are locked, damaged or gone, or after the app crashed."""

import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import override

import pytest
from fake_core import ScriptedJob, ScriptedRunner, started_manager, stored_run
from fakes import WAIT_S
from jobs_harness import LOCKED, state_of, wait_idle

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Progress
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.runs import RunStore, RunStoreError

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
ECHO = LocalRunner("engine_targets:echo")
TRANSCRIPT = Transcript(utterances=(), model="tiny", language="de")


class _Store(RunStore):
    """A run store whose status writes fail while `failing(status)` says so."""

    def __init__(self, root: Path, failing: Callable[[JobStatus], bool]) -> None:
        super().__init__(root)
        self.failing = failing

    @override
    def save_status(self, run_id: str, status: JobStatus) -> None:
        if self.failing(status):
            raise PermissionError(LOCKED)
        super().save_status(run_id, status)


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

    assert state_of(manager, stuck) is JobState.FAILED
    assert state_of(manager, fine) is JobState.FAILED
    assert f"Could not save the recovered status of {stuck}" in caplog.text


# Status writes that fail while jobs run -----------------------------------------------------------


def test_progress_that_cannot_be_saved_does_not_fail_the_job(tmp_path: Path) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    store = _Store(tmp_path, lambda s: s.state is JobState.RUNNING and s.progress > 0)
    manager = started_manager(store, NOW)
    try:
        manager.enqueue(run_id, OPTIONS, ECHO)
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.DONE
    assert store.load_status(run_id) == status


def test_enqueue_that_cannot_be_saved_changes_nothing(tmp_path: Path) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    full = [True]
    store = _Store(tmp_path, lambda _: full[0])
    manager = started_manager(store, NOW)
    try:
        with pytest.raises(PermissionError):
            manager.enqueue(run_id, OPTIONS, ECHO)
        assert manager.watch.status(run_id) is None
        assert not manager.watch.busy
        full[0] = False
        manager.enqueue(run_id, OPTIONS, ECHO)  # works once the file is free again
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.DONE


def test_job_whose_start_cannot_be_saved_fails_and_the_queue_goes_on(tmp_path: Path) -> None:
    _, first = stored_run(tmp_path, NOW)
    _, second = stored_run(tmp_path, NOW)
    broken = [first]
    store = _Store(tmp_path, lambda s: bool(broken) and s.stage == "Starting")
    manager = started_manager(store, NOW)
    try:
        manager.enqueue(first, OPTIONS, ECHO)
        assert manager.watch.wait_finished(first, timeout=WAIT_S)
        broken.clear()
        manager.enqueue(second, OPTIONS, ECHO)
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    failed, done = manager.watch.status(first), manager.watch.status(second)
    assert failed is not None
    assert failed.state is JobState.FAILED
    assert failed.error is not None
    assert "PermissionError" in failed.error
    assert done is not None
    assert done.state is JobState.DONE


class _VanishedRunStore(RunStore):
    """A store whose run folder is gone: every status write is refused with a RunStoreError."""

    def __init__(self, root: Path, vanished: str) -> None:
        super().__init__(root)
        self.vanished = vanished

    @override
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
            assert manager.watch.wait_finished(vanished, timeout=WAIT_S)
            manager.enqueue(fine, OPTIONS, ScriptedRunner(ScriptedJob([Done(TRANSCRIPT)])))
            assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert state_of(manager, vanished) is JobState.FAILED
    assert state_of(manager, fine) is JobState.DONE
    assert f"Transcription of {vanished} ended early" in caplog.text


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
            assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert state_of(manager, run_id) is JobState.DONE
    assert f"Could not save the status of {run_id}" in caplog.text
    assert "InvalidTransitionError" not in caplog.text
    assert "A done job cannot become failed" not in caplog.text
    assert store.load_transcript(run_id) == TRANSCRIPT.model_copy(update={"job_started_at": NOW})
    stored = store.load_status(run_id)
    assert stored is not None
    assert stored.state is JobState.RUNNING  # what the disk says: the write was refused

    restarted = JobManager(store, now=lambda: NOW)
    restarted.load_existing()

    done = restarted.watch.status(run_id)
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
        os.utime(store.folders.run_dir(run_id) / name, (long_ago, long_ago))
    store.save_status(run_id, JobStatus(state=JobState.RUNNING, started_at=NOW))
    manager = JobManager(store, now=lambda: NOW)

    manager.load_existing()

    assert state_of(manager, run_id) is JobState.FAILED


def test_a_stale_queued_status_is_a_failure_even_with_a_transcript(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    store.save_transcript(run_id, TRANSCRIPT)
    store.save_status(run_id, JobStatus(state=JobState.QUEUED))
    manager = JobManager(store, now=lambda: NOW)

    manager.load_existing()

    assert state_of(manager, run_id) is JobState.FAILED


# Statuses read back after a restart --------------------------------------------------------------


def test_unfinished_jobs_are_failed_after_restart(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    store.save_status(run_id, JobStatus(state=JobState.RUNNING, stage="Transcribing Mic"))

    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    assert store.load_status(run_id) == status


def test_unreadable_status_file_fails_only_that_run(tmp_path: Path) -> None:
    store, broken = stored_run(tmp_path, NOW)
    _, fine = stored_run(tmp_path, NOW)
    store.save_status(fine, JobStatus(state=JobState.DONE))
    (store.folders.run_dir(broken) / "transcription.json").write_text("{not json", encoding="utf-8")

    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    status = manager.watch.status(broken)
    assert status is not None
    assert status.state is JobState.FAILED
    assert status.error is not None
    assert "transcription.json" in status.error
    assert manager.watch.status(fine) == JobStatus(state=JobState.DONE)
