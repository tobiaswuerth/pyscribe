from datetime import timedelta

import pytest
from samples import NOW
from stage_views import stage_view

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState
from pyscribe.ui.control.cleanup import AudioPlan, audio_plan


def test_audio_that_is_gone_is_deleted_whatever_the_rule_says() -> None:
    view = stage_view(audio_deleted=True, transcribed=True)

    assert audio_plan("7d", view) == AudioPlan("deleted", "7d")


def test_audio_of_a_running_recording_is_kept_with_the_rule_noted() -> None:
    view = stage_view(recording=RecorderState.RECORDING)

    assert audio_plan("summary", view) == AudioPlan("recording", "summary")


def test_a_transcribed_run_with_a_date_rule_is_scheduled_at_the_due_time() -> None:
    plan = audio_plan("7d", stage_view(transcribed=True))

    assert plan == AudioPlan("scheduled", "7d", NOW + timedelta(days=7))


@pytest.mark.parametrize("job", [None, JobState.DONE])
def test_a_settled_transcription_lets_the_rule_schedule(job: JobState | None) -> None:
    assert audio_plan("1d", stage_view(transcribed=True, job=job)).fate == "scheduled"


@pytest.mark.parametrize("job", [JobState.FAILED, JobState.CANCELLED, JobState.RUNNING])
def test_a_transcription_that_may_be_tried_again_keeps_the_audio(job: JobState) -> None:
    assert audio_plan("1d", stage_view(transcribed=True, job=job)).fate == "kept"


def test_without_a_transcript_the_audio_is_kept() -> None:
    assert audio_plan("transcript", stage_view()).fate == "kept"


def test_an_event_rule_waits_for_its_event_and_names_the_rule() -> None:
    plan = audio_plan("export", stage_view(transcribed=True, summary=True))

    assert plan == AudioPlan("waiting", "export")


def test_an_event_rule_is_scheduled_once_its_event_happened() -> None:
    plan = audio_plan("summary", stage_view(transcribed=True, summary=True))

    assert plan.fate == "scheduled"
    assert plan.due == NOW


def test_the_never_rule_keeps_the_audio() -> None:
    assert audio_plan("never", stage_view(transcribed=True)) == AudioPlan("kept", "never")


def test_an_unreadable_run_with_an_event_rule_waits() -> None:
    assert audio_plan("summary", stage_view(readable=False)).fate == "waiting"
