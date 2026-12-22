from datetime import UTC, datetime

import pytest

from pyscribe.domain.errors import InvalidTransitionError, UserError, describe
from pyscribe.domain.jobs import JobState, JobStatus, recover_after_restart, transition

NOW = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)


def test_happy_path() -> None:
    status = JobStatus(state=JobState.QUEUED, model="m")
    status = transition(status, JobState.RUNNING, at=NOW)
    status = status.with_progress("Transcribing Mic", 0.5)
    status = transition(status, JobState.DONE, at=NOW)

    assert status.state is JobState.DONE
    assert status.progress == 1.0
    assert status.started_at == NOW
    assert status.finished_at == NOW


def test_failure_keeps_the_error() -> None:
    running = transition(JobStatus(state=JobState.QUEUED), JobState.RUNNING, at=NOW)

    failed = transition(running, JobState.FAILED, at=NOW, error="CUDA out of memory")

    assert failed.error == "CUDA out of memory"


def test_an_error_that_names_a_path_no_codec_reads_can_be_stored() -> None:
    running = JobStatus(state=JobState.RUNNING)

    failed = transition(running, JobState.FAILED, at=NOW, error="Cannot open M\udcfcller.wav")

    assert JobStatus.model_validate_json(failed.model_dump_json()).error == (
        "Cannot open M?ller.wav"
    )


def test_queued_job_can_be_cancelled() -> None:
    cancelled = transition(JobStatus(state=JobState.QUEUED), JobState.CANCELLED, at=NOW)

    assert cancelled.state is JobState.CANCELLED


@pytest.mark.parametrize("final", [JobState.DONE, JobState.FAILED, JobState.CANCELLED])
def test_finished_job_can_be_requeued(final: JobState) -> None:
    status = JobStatus(state=final, error="x", progress=1.0)

    requeued = transition(status, JobState.QUEUED, at=NOW)

    assert requeued.state is JobState.QUEUED
    assert requeued.error is None
    assert requeued.progress == 0.0
    assert requeued.finished_at is None


@pytest.mark.parametrize(
    ("start", "target"),
    [
        (JobState.QUEUED, JobState.DONE),
        (JobState.RUNNING, JobState.QUEUED),
        (JobState.DONE, JobState.RUNNING),
    ],
)
def test_invalid_transitions_are_rejected(start: JobState, target: JobState) -> None:
    with pytest.raises(InvalidTransitionError):
        transition(JobStatus(state=start), target, at=NOW)


def test_progress_is_clamped() -> None:
    status = JobStatus(state=JobState.RUNNING)

    assert status.with_progress("x", 1.7).progress == 1.0
    assert status.with_progress("x", -1).progress == 0.0
    assert status.with_progress("x", float("nan")).progress == 0.0


@pytest.mark.parametrize(
    ("start", "target"),
    [
        (JobState.RUNNING, JobState.FAILED),
        (JobState.FAILED, JobState.QUEUED),
        (JobState.RUNNING, JobState.DONE),
    ],
)
def test_a_new_state_leaves_no_measure_or_time_left_of_the_stage_before(
    start: JobState, target: JobState
) -> None:
    status = JobStatus(state=start, stage_progress=0.6, remaining_s=30.0)

    after = transition(status, target, at=NOW)

    assert (after.stage_progress, after.remaining_s) == (None, None)


def test_a_job_cut_off_by_a_restart_keeps_no_measure_or_time_left_of_its_stage() -> None:
    running = JobStatus(state=JobState.RUNNING, stage_progress=0.5, remaining_s=600.0)

    recovered = recover_after_restart(running, at=NOW)

    assert (recovered.state, recovered.stage_progress, recovered.remaining_s) == (
        JobState.FAILED,
        None,
        None,
    )


def test_a_stage_carries_how_far_it_is_and_its_time_left() -> None:
    status = JobStatus(state=JobState.RUNNING).with_progress(
        "Finding speakers", 0.9, stage_fraction=0.4, remaining_s=75.0
    )

    assert (status.stage_progress, status.remaining_s) == (0.4, 75.0)
    assert status.with_progress("Finding speakers", 0.95).stage_progress is None


@pytest.mark.parametrize(
    ("stage_fraction", "remaining_s", "kept"),
    [
        (1.7, -3.0, (1.0, None)),
        (-0.2, float("inf"), (0.0, None)),
        (float("nan"), float("nan"), (None, None)),
        (None, 0.0, (None, 0.0)),
    ],
)
def test_how_far_a_stage_is_and_its_time_left_are_clamped_to_what_can_be_shown(
    stage_fraction: float | None, remaining_s: float, kept: tuple[float | None, float | None]
) -> None:
    status = JobStatus(state=JobState.RUNNING).with_progress(
        "x", 0.5, stage_fraction=stage_fraction, remaining_s=remaining_s
    )

    assert (status.stage_progress, status.remaining_s) == kept


@pytest.mark.parametrize("state", [JobState.QUEUED, JobState.RUNNING])
def test_unfinished_jobs_fail_after_restart(state: JobState) -> None:
    recovered = recover_after_restart(JobStatus(state=state), at=NOW)

    assert recovered.state is JobState.FAILED
    assert recovered.error is not None
    assert "closed" in recovered.error


def test_finished_jobs_survive_restart_unchanged() -> None:
    status = JobStatus(state=JobState.DONE, progress=1.0)

    assert recover_after_restart(status, at=NOW) == status


def test_a_failure_meant_for_the_user_is_shown_without_its_class_name() -> None:
    assert describe(UserError("Choose another folder.")) == "Choose another folder."
    assert describe(ValueError("bad value")) == "ValueError: bad value"
