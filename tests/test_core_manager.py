from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from itertools import count
from pathlib import Path
from typing import override

import pytest
from fake_core import ScriptedJob, ScriptedRunner
from fakes import FakeClock
from hang_guards import WAIT_S, wait_until
from jobs_harness import wait_idle

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Progress
from pyscribe.jobs.manager import JobManager
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()


def _run(store: RunStore) -> str:
    run_id, _ = store.folders.create(NOW)
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
    )
    store.save_info(
        RunInfo(
            id=run_id, created=NOW, duration_s=1, state=RecordingState.COMPLETE, tracks=(track,)
        )
    )
    return run_id


def _running(tmp_path: Path) -> tuple[JobManager, RunStore, str, ScriptedJob]:
    store = RunStore(tmp_path)
    run_id = _run(store)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.start()
    job = ScriptedJob()
    manager.enqueue(run_id, OPTIONS, ScriptedRunner(job))
    wait_until(
        lambda: (s := manager.watch.status(run_id)) is not None and s.state is JobState.RUNNING,
        what="the job to run",
    )
    return manager, store, run_id, job


def test_statuses_cannot_be_reloaded_while_a_job_is_running(tmp_path: Path) -> None:
    manager, _, run_id, _ = _running(tmp_path)
    try:
        with pytest.raises(InvalidTransitionError, match="Wait for the running transcriptions"):
            manager.load_existing()
        status = manager.watch.status(run_id)
    finally:
        manager.cancel(run_id)
        manager.shutdown()

    assert status is not None
    assert status.state is JobState.RUNNING


def test_runs_that_were_never_transcribed_have_no_status(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    _run(store)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)

    manager.load_existing()

    assert manager.watch.statuses() == {}


def test_waiting_for_a_running_job_gives_up_at_the_timeout(tmp_path: Path) -> None:
    manager, _, run_id, _ = _running(tmp_path)
    try:
        finished = manager.watch.wait_finished(run_id, timeout=0)
        idle = not manager.watch.busy
        manager.cancel(run_id)
        finished_after_cancel = manager.watch.wait_finished(run_id, timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert (finished, idle) == (False, False)
    assert finished_after_cancel is True


def test_a_running_job_cannot_be_forgotten_but_a_finished_one_can(tmp_path: Path) -> None:
    manager, _, run_id, _ = _running(tmp_path)
    try:
        with pytest.raises(
            InvalidTransitionError, match=rf"Cannot forget run {run_id} while it is"
        ):
            manager.forget(run_id)
        manager.cancel(run_id)
        wait_idle(manager)
        manager.forget(run_id)
    finally:
        manager.shutdown()

    assert manager.watch.status(run_id) is None


class _CountingStore(RunStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.saved_progress: list[float] = []
        self.saved: list[JobStatus] = []

    @override
    def save_status(self, run_id: str, status: JobStatus) -> None:
        self.saved_progress.append(status.progress)
        self.saved.append(status)
        super().save_status(run_id, status)


def _saved_progress(tmp_path: Path, clock: Callable[[], float]) -> list[float]:
    store = _CountingStore(tmp_path)
    run_id = _run(store)
    manager = JobManager(store, now=lambda: NOW, clock=clock)
    manager.start()
    events: list[EngineEvent] = [
        Progress("Mic", 0.25),
        Progress("Mic", 0.5),
        Done(Transcript(utterances=(), model="tiny", language="de")),
    ]
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob(events)))
        wait_idle(manager)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.DONE
    return store.saved_progress


@pytest.mark.parametrize("start", [0.0, 1000.0])
def test_progress_within_a_second_of_the_last_saved_is_not_saved(
    tmp_path: Path, start: float
) -> None:
    saved = _saved_progress(tmp_path, FakeClock(start).now)

    # queued, running, the first progress, done
    assert saved == [0.0, 0.0, pytest.approx(0.25), 1.0]


def test_progress_a_second_after_the_last_saved_is_saved(tmp_path: Path) -> None:
    saved = _saved_progress(tmp_path, partial(next, count(0.0, 1.0)))

    assert saved == [0.0, 0.0, pytest.approx(0.25), pytest.approx(0.5), 1.0]


def test_a_job_is_starting_until_its_engine_reports_and_then_shows_its_time_left(
    tmp_path: Path,
) -> None:
    store = _CountingStore(tmp_path)
    run_id = _run(store)
    manager = JobManager(store, now=lambda: NOW, clock=partial(next, count(0.0, 60.0)))
    manager.start()
    events: list[EngineEvent] = [
        Progress("Transcribing", 0.0, 0.0),
        Progress("Transcribing", 0.4, 0.5),
        Done(Transcript(utterances=(), model="tiny", language="de")),
    ]
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob(events)))
        wait_idle(manager)
    finally:
        manager.shutdown()

    running, first, second = store.saved[1:4]
    assert (running.state, running.stage) == (JobState.RUNNING, "Starting")
    assert (first.stage_progress, first.remaining_s) == (0.0, None)
    assert (second.stage_progress, second.remaining_s) == (0.5, 60.0)


def test_a_stage_that_runs_again_after_a_notice_counts_its_pace_from_its_new_start(
    tmp_path: Path,
) -> None:
    """As when the Apple GPU failed and the job transcribes again on the processor."""
    store = _CountingStore(tmp_path)
    run_id = _run(store)
    manager = JobManager(store, now=lambda: NOW, clock=partial(next, count(0.0, 60.0)))
    manager.start()
    events: list[EngineEvent] = [
        Progress("Transcribing", 0.0, 0.0),
        Progress("Transcribing", 0.4, 0.4),
        Progress("The Apple GPU failed; transcribing on the processor", 0.0),
        Progress("Transcribing", 0.0, 0.0),
        Progress("Transcribing", 0.5, 0.5),
        Done(Transcript(utterances=(), model="tiny", language="de")),
    ]
    try:
        manager.enqueue(run_id, OPTIONS, ScriptedRunner(ScriptedJob(events)))
        wait_idle(manager)
    finally:
        manager.shutdown()

    *_, last_progress, _done = store.saved
    assert (last_progress.stage_progress, last_progress.remaining_s) == (0.5, 60.0)


def test_shutting_down_a_manager_that_never_started_does_nothing(tmp_path: Path) -> None:
    manager = JobManager(RunStore(tmp_path), now=lambda: NOW, clock=FakeClock().now)

    manager.shutdown()

    assert not manager.watch.busy


def test_cancelling_an_unknown_or_finished_run_changes_nothing(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    finished = JobStatus(state=JobState.DONE, finished_at=NOW)
    store.save_status(run_id, finished)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing()

    manager.cancel("2026-01-01_00-00-00")
    manager.cancel(run_id)

    assert manager.watch.statuses() == {run_id: finished}
