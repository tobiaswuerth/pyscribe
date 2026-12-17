import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import override

import pytest
from fake_core import ScriptedJob, started_manager, stored_run
from hang_guards import wait_until
from jobs_harness import EngineRunners, state_of, wait_idle

from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Failed, Progress
from pyscribe.jobs.runners import ON_THE_PROCESSOR, GpuFirstJob, RunningJob
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 12, 10, 9, tzinfo=UTC)
DONE = Done(Transcript(utterances=(), model="german-turbo", language="de"))


class _Switch:
    def __init__(self, *, on: bool = True) -> None:
        self.is_on = on
        self.failures: list[str] = []

    def on(self) -> bool:
        return self.is_on

    def failed(self, reason: str) -> None:
        self.is_on = False
        self.failures.append(reason)


def _events(job: RunningJob) -> list[EngineEvent]:
    events: list[EngineEvent] = []

    def ended() -> bool:
        if (event := job.poll(0.0)) is not None:
            events.append(event)
        return bool(events) and isinstance(events[-1], Done | Failed)

    wait_until(ended, what="the job to end with a transcript or a failure")
    return events


def _gpu_first(gpu: list[EngineEvent], processor: list[EngineEvent], switch: _Switch) -> RunningJob:
    started: list[bool] = []

    def start(*, apple_gpu: bool) -> RunningJob:
        started.append(apple_gpu)
        return ScriptedJob(gpu if apple_gpu else processor)

    job = GpuFirstJob(start, switch)
    assert started == [True]
    return job


def test_a_job_the_apple_gpu_fails_runs_again_on_the_processor_and_turns_the_gpu_off() -> None:
    switch = _Switch()
    job = _gpu_first([Failed("RuntimeError: Metal ran out of memory")], [DONE], switch)

    events = _events(job)

    assert events == [Progress(ON_THE_PROCESSOR, 0.0), DONE]
    assert switch.failures == ["RuntimeError: Metal ran out of memory"]


def test_a_job_that_fails_on_the_processor_too_leaves_the_gpu_on() -> None:
    switch = _Switch()
    job = _gpu_first([Failed("no network")], [Failed("no network either")], switch)

    events = _events(job)

    assert events == [Progress(ON_THE_PROCESSOR, 0.0), Failed("no network either")]
    assert switch.failures == []


def test_a_job_the_apple_gpu_finishes_runs_once() -> None:
    switch = _Switch()
    job = _gpu_first([Progress("Transcribing", 0.5), DONE], [], switch)

    assert _events(job) == [Progress("Transcribing", 0.5), DONE]
    assert switch.failures == []


def _transcribed(
    tmp_path: Path, switch: _Switch, engine_runners: EngineRunners
) -> tuple[JobState | None, Transcript | None]:
    _, run_id = stored_run(tmp_path, NOW)
    store = RunStore(tmp_path)
    manager = started_manager(store, NOW)
    runner = engine_runners("fails_on_the_apple_gpu", gpu=switch)
    try:
        manager.enqueue(run_id, TranscriptionOptions(diarize=False), runner)
        wait_idle(manager)
    finally:
        manager.shutdown()
    return state_of(manager, run_id), store.load_transcript(run_id)


def test_a_transcription_the_apple_gpu_fails_is_saved_from_the_processor(
    tmp_path: Path, engine_runners: EngineRunners
) -> None:
    switch = _Switch()

    state, transcript = _transcribed(tmp_path, switch, engine_runners)

    assert state is JobState.DONE
    assert transcript is not None
    assert [u.text for u in transcript.utterances] == ["on the processor"]
    assert switch.failures == ["RuntimeError: Metal ran out of memory"]


def test_with_the_apple_gpu_off_a_transcription_runs_on_the_processor_alone(
    tmp_path: Path, engine_runners: EngineRunners
) -> None:
    switch = _Switch(on=False)

    state, _ = _transcribed(tmp_path, switch, engine_runners)

    assert state is JobState.DONE
    assert switch.failures == []


def test_a_job_aborted_on_the_apple_gpu_never_tries_the_processor() -> None:
    started: list[bool] = []

    def start(*, apple_gpu: bool) -> RunningJob:
        started.append(apple_gpu)
        return ScriptedJob()

    job = GpuFirstJob(start, _Switch())
    job.cancel()

    assert job.finished
    assert job.poll(0.0) is None
    assert started == [True]


def test_aborting_a_transcription_on_the_apple_gpu_cancels_it(
    tmp_path: Path, engine_runners: EngineRunners
) -> None:
    _, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(RunStore(tmp_path), NOW)
    switch = _Switch()
    runner = engine_runners("hang", gpu=switch)
    try:
        manager.enqueue(run_id, TranscriptionOptions(diarize=False), runner)
        wait_until(
            lambda: (s := manager.watch.status(run_id)) is not None and s.stage == "Hanging",
            what="the job to reach its hanging stage",
        )
        manager.cancel(run_id)
        wait_idle(manager)
    finally:
        manager.shutdown()

    assert state_of(manager, run_id) is JobState.CANCELLED
    assert switch.failures == []


class _BrokenSwitch(_Switch):
    @override
    def failed(self, reason: str) -> None:
        del reason
        msg = "cannot save"
        raise ValueError(msg)  # as the settings' JSON encoder does


def test_a_switch_that_cannot_turn_off_costs_no_transcript(
    caplog: pytest.LogCaptureFixture,
) -> None:
    job = _gpu_first([Failed("RuntimeError: Metal ran out of memory")], [DONE], _BrokenSwitch())

    with caplog.at_level(logging.WARNING):
        events = _events(job)

    assert events == [Progress(ON_THE_PROCESSOR, 0.0), DONE]
    assert "Could not turn the Apple GPU off" in caplog.text
    assert "cannot save" in caplog.text
