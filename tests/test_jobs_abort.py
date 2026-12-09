"""Abort while a job is still starting, and the signal that carries Abort to the runner."""

import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import override

from fake_core import PlainRunner, ScriptedJob, ScriptedRunner, started_manager, stored_run
from fakes import WAIT_S
from jobs_harness import state_of, wait_idle

from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.runners import CancelSignal, RunningJob
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
OPTIONS = TranscriptionOptions()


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
        assert manager.watch.wait_finished(run_id, timeout=10)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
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
    assert state_of(manager, run_id) is JobState.CANCELLED


def test_abort_that_arrives_before_the_job_is_handed_over_stops_it_afterwards(
    tmp_path: Path,
) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(RunStore(tmp_path), NOW)
    job = ScriptedJob()

    class _AbortedWhileStarting(ScriptedRunner):
        @override
        def start(
            self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
        ) -> RunningJob:
            manager.cancel(run_id)
            return super().start(run_dir, info, options, cancel)

    try:
        manager.enqueue(run_id, OPTIONS, _AbortedWhileStarting(job))
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    assert job.finished
    assert state_of(manager, run_id) is JobState.CANCELLED


def test_a_start_that_fails_without_abort_is_still_a_failure(tmp_path: Path) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(RunStore(tmp_path), NOW)
    runner = _StartsSlowly()
    runner.interrupted.set()  # the start ends at once and raises, nobody pressed Abort
    try:
        manager.enqueue(run_id, OPTIONS, runner)
        assert wait_idle(manager, timeout=WAIT_S)
    finally:
        manager.shutdown()

    status = manager.watch.status(run_id)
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
