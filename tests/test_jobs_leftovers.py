"""What the job queue does with remote jobs left behind, failed saves and a crash's evidence."""

import logging
import os
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import override

import pytest
from fake_core import ScriptedJob, ScriptedRunner, started_manager, stored_run
from fakes import WAIT_S
from jobs_harness import wait_idle

from pyscribe.domain.errors import UserError
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, Failed
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import RunningJob
from pyscribe.storage.runs import RunStore, RunStoreError

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
TRANSCRIPT = Transcript(utterances=(), model="tiny", language="de")
LEFT = "http://worker.example/v1/jobs/left"
NEW = "http://worker.example/v1/jobs/new"


class _Store(RunStore):
    """A run store whose status writes fail with `error`, or wait for `gate`, once armed."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.error: Exception | None = None
        self.gate: threading.Event | None = None
        self.gated_state = JobState.FAILED
        self.saving = threading.Event()

    @override
    def save_status(self, run_id: str, status: JobStatus) -> None:
        if self.error is not None:
            raise self.error
        if self.gate is not None and status.state is self.gated_state:
            self.saving.set()
            self.gate.wait(WAIT_S)
        super().save_status(run_id, status)


class _Releasing(ScriptedRunner):
    """Releases every job it is asked about, and remembers which."""

    def __init__(self, job: ScriptedJob) -> None:
        super().__init__(job)
        self.asked: list[str] = []

    @override
    def release(self, reference: str) -> bool:
        self.asked.append(reference)
        return True


def _run(manager: JobManager, run_id: str, runner: ScriptedRunner) -> None:
    manager.enqueue(run_id, OPTIONS, runner)
    assert wait_idle(manager, timeout=WAIT_S)


def _status(manager: JobManager, run_id: str) -> JobStatus:
    status = manager.watch.status(run_id)
    assert status is not None
    return status


def test_a_job_left_on_the_worker_during_this_session_is_released_before_the_next_job(
    tmp_path: Path,
) -> None:
    store, first = stored_run(tmp_path, NOW)
    _, second = stored_run(tmp_path, NOW + timedelta(seconds=1))
    manager = started_manager(store, NOW)
    runner = _Releasing(ScriptedJob([Done(TRANSCRIPT)]))
    try:
        _run(manager, first, ScriptedRunner(ScriptedJob([Failed("lost")], reference=LEFT)))
        _run(manager, second, runner)
    finally:
        manager.shutdown()

    assert runner.asked == [LEFT]
    assert _status(manager, first).remote_job is None


def test_transcribing_a_run_again_still_releases_the_job_it_left_behind(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    runner = _Releasing(ScriptedJob([Done(TRANSCRIPT)], reference=NEW))
    try:
        _run(manager, run_id, ScriptedRunner(ScriptedJob([Failed("lost")], reference=LEFT)))
        _run(manager, run_id, runner)
    finally:
        manager.shutdown()

    assert runner.asked == [LEFT]


def test_a_local_job_does_not_erase_the_remote_job_an_earlier_run_left(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    try:
        _run(manager, run_id, ScriptedRunner(ScriptedJob([Failed("lost")], reference=LEFT)))
        _run(manager, run_id, ScriptedRunner(ScriptedJob([Done(TRANSCRIPT)])))
    finally:
        manager.shutdown()

    stored = store.load_status(run_id)
    assert stored is not None
    assert stored.remote_job == LEFT


@pytest.mark.parametrize("error", [PermissionError("locked"), RunStoreError("gone")])
def test_cancelling_a_queued_job_works_although_its_status_cannot_be_saved(
    tmp_path: Path, error: Exception
) -> None:
    store = _Store(tmp_path)
    _, run_id = stored_run(tmp_path, NOW)
    manager = JobManager(store, now=lambda: NOW)  # not started: the job stays queued
    manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob()))
    store.error = error

    manager.cancel(run_id)

    assert _status(manager, run_id).state is JobState.CANCELLED


def test_status_readers_do_not_wait_while_a_finished_job_is_written(tmp_path: Path) -> None:
    store = _Store(tmp_path)
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    store.gate = gate = threading.Event()
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob([Failed("no")])))
        assert store.saving.wait(WAIT_S)
        reader = threading.Thread(target=manager.watch.statuses)
        reader.start()
        reader.join(5)
        blocked = reader.is_alive()
    finally:
        gate.set()
        manager.shutdown()

    assert not blocked


def test_nobody_sees_a_job_finish_before_its_status_is_saved(tmp_path: Path) -> None:
    store = _Store(tmp_path)
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    store.gate = gate = threading.Event()
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob([Failed("no")])))
        assert store.saving.wait(WAIT_S)
        seen_early = manager.watch.wait_finished(run_id, timeout=0.3)
    finally:
        gate.set()
        manager.shutdown()

    assert not seen_early


def _crashed_while_running(store: RunStore, run_id: str, started: datetime) -> JobManager:
    store.save_status(run_id, JobStatus(state=JobState.RUNNING, started_at=started))
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    return manager


def _set_mtime(path: Path, when: datetime) -> None:
    os.utime(path, (when.timestamp(), when.timestamp()))


def test_a_transcript_of_this_job_counts_whatever_the_clock_of_the_disk_says(
    tmp_path: Path,
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    started = NOW - timedelta(hours=1)
    store.save_transcript(run_id, TRANSCRIPT.model_copy(update={"job_started_at": started}))
    _set_mtime(store.folders.run_dir(run_id) / "transcript.json", started - timedelta(days=1))

    manager = _crashed_while_running(store, run_id, started)

    assert _status(manager, run_id).state is JobState.DONE


def test_a_transcript_of_an_earlier_job_does_not_count_whatever_the_clock_says(
    tmp_path: Path,
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    started = NOW - timedelta(hours=1)
    earlier = started - timedelta(days=2)
    store.save_transcript(run_id, TRANSCRIPT.model_copy(update={"job_started_at": earlier}))
    _set_mtime(store.folders.run_dir(run_id) / "transcript.json", NOW + timedelta(days=1))

    manager = _crashed_while_running(store, run_id, started)

    assert _status(manager, run_id).state is JobState.FAILED


def test_a_saved_transcript_carries_the_start_of_the_job_that_made_it(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    try:
        _run(manager, run_id, ScriptedRunner(ScriptedJob([Done(TRANSCRIPT)])))
    finally:
        manager.shutdown()

    saved = store.load_transcript(run_id)
    assert saved is not None
    assert saved.job_started_at == NOW


def test_jobs_found_unfinished_after_a_restart_fail_with_the_text_the_owner_chose(
    tmp_path: Path,
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    store.save_status(run_id, JobStatus(state=JobState.QUEUED))
    manager = JobManager(store, now=lambda: NOW, restart_message="The worker restarted.")

    manager.load_existing()

    assert _status(manager, run_id).error == "The worker restarted."


class _CannotStart(ScriptedRunner):
    def __init__(self, error: Exception) -> None:
        super().__init__(ScriptedJob())
        self.error = error

    @override
    def start(self, *_arguments: object) -> RunningJob:
        raise self.error


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (UserError("Choose another folder."), "Choose another folder."),
        (ValueError("bad value"), "ValueError: bad value"),
    ],
)
def test_a_job_that_cannot_start_shows_its_error_as_the_error_wants(
    tmp_path: Path, error: Exception, shown: str
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    try:
        _run(manager, run_id, _CannotStart(error))
    finally:
        manager.shutdown()

    assert _status(manager, run_id).error == shown


def test_a_run_that_is_being_queued_cannot_be_queued_a_second_time(tmp_path: Path) -> None:
    store = _Store(tmp_path)
    _, run_id = stored_run(tmp_path, NOW)
    manager = JobManager(store, now=lambda: NOW)
    store.gated_state = JobState.QUEUED
    store.gate = gate = threading.Event()
    failures: list[Exception] = []

    def enqueue() -> None:
        try:
            manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob()))
        except RuntimeError as error:
            failures.append(error)

    first = threading.Thread(target=enqueue)
    first.start()
    assert store.saving.wait(WAIT_S)
    enqueue()
    gate.set()
    first.join(WAIT_S)
    assert not first.is_alive()

    assert len(failures) == 1


def test_a_damaged_transcript_is_no_proof_that_a_crashed_job_finished(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    (store.folders.run_dir(run_id) / "transcript.json").write_text("{not json", encoding="utf-8")

    manager = _crashed_while_running(store, run_id, NOW - timedelta(hours=1))

    assert _status(manager, run_id).state is JobState.FAILED


class _BreaksOnFinish(RunStore):
    """A store with a bug: it raises something that is no disk problem for a finished status."""

    @override
    def save_status(self, run_id: str, status: JobStatus) -> None:
        if status.state in FINISHED:
            msg = "unexpected"
            raise ValueError(msg)
        super().save_status(run_id, status)


def test_an_unexpected_failure_to_record_the_outcome_still_ends_the_job_and_the_queue_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _, first = stored_run(tmp_path, NOW)
    _, second = stored_run(tmp_path, NOW + timedelta(seconds=1))
    manager = started_manager(_BreaksOnFinish(tmp_path), NOW)
    try:
        with caplog.at_level(logging.ERROR):
            _run(manager, first, ScriptedRunner(ScriptedJob([Failed("no")])))
            _run(manager, second, ScriptedRunner(ScriptedJob([Done(TRANSCRIPT)])))
    finally:
        manager.shutdown()

    assert _status(manager, first).state is JobState.FAILED
    assert _status(manager, second).state is JobState.DONE
    assert f"Could not record the outcome of {first}" in caplog.text
