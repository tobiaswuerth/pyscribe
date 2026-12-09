"""What becomes of the worker jobs a crashed app left behind, in memory and on disk."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import override

import pytest
from fake_core import ScriptedJob, ScriptedRunner, stored_run
from fakes import WAIT_S, wait_until
from jobs_harness import wait_idle

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done
from pyscribe.jobs.manager import JobManager
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()
TRANSCRIPT = Transcript(utterances=(), model="tiny", language="de")
FIRST = "http://worker.example/v1/jobs/run-1"
SECOND = "http://worker.example/v1/jobs/run-2"


class _Runner(ScriptedRunner):
    """Releases by `answer(reference)`, which may raise."""

    def __init__(self, answer: Callable[[str], bool], job: ScriptedJob | None = None) -> None:
        super().__init__(job or ScriptedJob([Done(TRANSCRIPT)]))
        self.answer = answer
        self.asked: list[str] = []

    @override
    def release(self, reference: str) -> bool:
        self.asked.append(reference)
        return self.answer(reference)


def _crashed(store: RunStore, run_id: str, reference: str) -> None:
    store.save_status(
        run_id, JobStatus(state=JobState.RUNNING, started_at=NOW, remote_job=reference)
    )


def _run_one_job(manager: JobManager, store: RunStore, runner: _Runner) -> str:
    """Transcribe a fresh run, which releases the orphans first."""
    _, run_id = stored_run(store.folders.root, NOW + timedelta(minutes=5))
    manager.start()
    try:
        manager.enqueue(run_id, OPTIONS, runner)
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()
    return run_id


def _remote_job(manager: JobManager, store: RunStore, run_id: str) -> tuple[str | None, str | None]:
    in_memory = manager.watch.status(run_id)
    on_disk = store.load_status(run_id)
    assert in_memory is not None
    assert on_disk is not None
    return in_memory.remote_job, on_disk.remote_job


def test_a_released_job_is_cleared_from_the_status_in_memory_and_on_disk(tmp_path: Path) -> None:
    store, crashed = stored_run(tmp_path, NOW)
    _crashed(store, crashed, FIRST)
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    runner = _Runner(lambda _reference: True)
    _run_one_job(manager, store, runner)

    assert runner.asked == [FIRST]
    assert _remote_job(manager, store, crashed) == (None, None)


@pytest.mark.parametrize("failing", [FIRST, SECOND])
def test_a_release_that_fails_does_not_stop_the_others(tmp_path: Path, failing: str) -> None:
    store, first = stored_run(tmp_path, NOW)
    _, second = stored_run(tmp_path, NOW + timedelta(seconds=1))
    _crashed(store, first, FIRST)
    _crashed(store, second, SECOND)

    def answer(reference: str) -> bool:
        if reference == failing:
            msg = "worker offline"
            raise ConnectionError(msg)
        return True

    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    runner = _Runner(answer)
    _run_one_job(manager, store, runner)

    assert sorted(runner.asked) == [FIRST, SECOND]
    kept = {FIRST: first, SECOND: second}[failing]
    released = second if kept == first else first
    assert _remote_job(manager, store, released) == (None, None)
    assert _remote_job(manager, store, kept) == (failing, failing)


def test_a_job_that_is_not_this_workers_stays_recorded_and_the_others_are_released(
    tmp_path: Path,
) -> None:
    store, first = stored_run(tmp_path, NOW)
    _, second = stored_run(tmp_path, NOW + timedelta(seconds=1))
    _crashed(store, first, FIRST)
    _crashed(store, second, SECOND)
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    runner = _Runner(lambda reference: reference == SECOND)
    _run_one_job(manager, store, runner)

    assert _remote_job(manager, store, first) == (FIRST, FIRST)
    assert _remote_job(manager, store, second) == (None, None)


def test_the_orphans_are_forgotten_when_the_runs_are_read_again(tmp_path: Path) -> None:
    store, crashed = stored_run(tmp_path, NOW)
    _crashed(store, crashed, FIRST)
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    store.save_status(crashed, JobStatus(state=JobState.FAILED, finished_at=NOW))  # other settings
    manager.load_existing()

    runner = _Runner(lambda _reference: True)
    _run_one_job(manager, store, runner)

    assert runner.asked == []


def test_an_orphan_whose_run_got_a_newer_job_leaves_that_job_recorded(tmp_path: Path) -> None:
    newer = "http://worker.example/v1/jobs/run-3"
    store, crashed = stored_run(tmp_path, NOW)
    _crashed(store, crashed, FIRST)
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    manager.start()
    offline = _Runner(lambda _reference: False, ScriptedJob([Done(TRANSCRIPT)], reference=newer))
    # The worker could not be asked about FIRST (not its job); the run is transcribed again.
    try:
        manager.enqueue(crashed, OPTIONS, offline)
        assert wait_idle(manager, timeout=WAIT_S)
        _, other = stored_run(tmp_path, NOW + timedelta(minutes=5))
        manager.enqueue(other, OPTIONS, _Runner(lambda reference: reference == FIRST))
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert _remote_job(manager, store, crashed) == (newer, newer)


def test_the_reference_of_a_running_job_is_visible_while_it_runs(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    job = ScriptedJob(reference=FIRST)
    manager = JobManager(store, now=lambda: NOW)
    manager.start()
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(job))

        wait_until(
            lambda: (s := manager.watch.status(run_id)) is not None and s.remote_job == FIRST
        )
        manager.cancel(run_id)
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()
