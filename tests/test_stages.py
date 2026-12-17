from dataclasses import replace
from datetime import timedelta
from itertools import product

import pytest
from samples import NOW
from stage_views import stage_view

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import Export
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.stages import (
    DELETE_AUDIO,
    EXPORT,
    SUMMARIZE,
    TRANSCRIBE,
    StageState,
    stage_states,
)
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.step_text import Moment, Part, StepText, step_texts


@pytest.mark.parametrize(
    ("view", "states"),
    [
        (stage_view(), ("done", "next", "pending", "pending", "pending")),
        (stage_view(transcribed=True), ("done", "done", "next", "ready", "ready")),
        (stage_view(transcribed=True, summary=True), ("done", "done", "done", "next", "ready")),
        (
            stage_view(transcribed=True, summary=True, exported=True),
            ("done", "done", "done", "done", "next"),
        ),
        (
            stage_view(transcribed=True, summary=True, exported=True, audio_deleted=True),
            ("done", "done", "done", "done", "done"),
        ),
        (
            stage_view(transcribed=True, audio_deleted=True),
            ("done", "done", "next", "ready", "done"),
        ),
        (stage_view(job=JobState.QUEUED), ("done", "running", "pending", "pending", "pending")),
        (stage_view(job=JobState.RUNNING), ("done", "running", "pending", "pending", "pending")),
        (stage_view(job=JobState.FAILED), ("done", "failed", "pending", "pending", "pending")),
        (stage_view(job=JobState.CANCELLED), ("done", "next", "pending", "pending", "pending")),
        (
            stage_view(job=JobState.RUNNING, transcribed=True, summary=True),
            ("done", "running", "done", "next", "pending"),
        ),
        (
            stage_view(job=JobState.FAILED, transcribed=True),
            ("done", "failed", "next", "ready", "ready"),
        ),
        (
            stage_view(recording=RecorderState.RECORDING),
            ("recording", "pending", "pending", "pending", "pending"),
        ),
        (
            stage_view(recording=RecorderState.PAUSED),
            ("paused", "pending", "pending", "pending", "pending"),
        ),
        (
            stage_view(readable=False, transcribed=True),
            ("failed", "done", "pending", "pending", "pending"),
        ),
    ],
)
def test_each_step_shows_how_far_the_recording_got(
    view: RunView, states: tuple[StageState, ...]
) -> None:
    assert stage_states(view, summarizing=False) == states


def test_a_summary_being_written_is_running_and_the_rest_can_still_be_done() -> None:
    view = stage_view(transcribed=True)

    assert stage_states(view, summarizing=True) == ("done", "done", "running", "next", "ready")


def test_a_summary_written_again_shows_as_running_until_it_is_ready() -> None:
    view = stage_view(transcribed=True, summary=True)

    assert stage_states(view, summarizing=True)[2] == "running"
    assert stage_states(view, summarizing=False)[2] == "done"


def test_a_step_is_blue_exactly_when_it_can_be_done_now() -> None:
    jobs = [None, *JobState]
    recordings = [None, *RecorderState]
    for job, transcribed, summary, exported, gone, recording, summarizing in product(
        jobs, *[[True, False]] * 4, recordings, [True, False]
    ):
        view = stage_view(
            job=job,
            transcribed=transcribed,
            summary=summary,
            exported=exported,
            audio_deleted=gone,
            recording=recording,
        )
        states = stage_states(view, summarizing=summarizing)
        idle = recording is None
        working = job in {JobState.QUEUED, JobState.RUNNING}
        settled = not working and job is not JobState.FAILED
        can = {
            TRANSCRIBE: idle and not gone and not transcribed and settled,
            DELETE_AUDIO: idle and transcribed and not gone and not working,
            SUMMARIZE: idle and transcribed and not summary and not summarizing and not working,
            EXPORT: idle and (transcribed or summary) and states[EXPORT] != "done",
        }
        doable = {step for step, state in enumerate(states) if state in {"next", "ready"}}
        blue = {step for step, state in enumerate(states) if state == "next"}
        assert doable == {step for step, able in can.items() if able}, (view, states)
        assert blue == ({min(doable)} if doable else set()), (view, states)


def test_a_recording_whose_audio_went_before_its_transcript_has_no_next_step() -> None:
    view = stage_view(audio_deleted=True)

    assert stage_states(view, summarizing=False) == (
        "done",
        "pending",
        "pending",
        "pending",
        "done",
    )


SETTINGS = Settings()
AT_NOW = Moment(NOW, 0.0)


@pytest.mark.parametrize(
    "status",
    [
        JobStatus(
            state=JobState.FAILED, error="Out of memory", finished_at=NOW + timedelta(hours=1)
        ),
        JobStatus(state=JobState.CANCELLED, finished_at=NOW + timedelta(hours=1)),
    ],
)
def test_a_transcription_that_failed_or_was_aborted_leaves_the_saved_note_current(
    status: JobStatus,
) -> None:
    saved = stage_view(transcribed=True, summary=True, exported=True)

    assert stage_states(replace(saved, status=status), summarizing=False)[EXPORT] == "done"


def test_a_note_saved_before_the_summary_or_transcript_changed_is_saved_again() -> None:
    saved = stage_view(transcribed=True, summary=True, exported=True)
    early = Export(folder="notes", file="20261126 - Plan.md", at=NOW - timedelta(hours=1))
    rewritten = replace(saved, notes=saved.notes.model_copy(update={"exports": (early,)}))
    retranscribed = replace(
        saved,
        status=JobStatus(state=JobState.DONE, finished_at=NOW + timedelta(minutes=5)),
    )

    assert stage_states(saved, summarizing=False)[EXPORT] == "done"
    assert stage_states(rewritten, summarizing=False)[EXPORT] == "next"
    assert stage_states(retranscribed, summarizing=False)[EXPORT] == "next"
    assert step_texts(
        rewritten, stage_states(rewritten, summarizing=False), None, SETTINGS, AT_NOW
    )[EXPORT] == StepText("Export", (Part("", "Up next"),))
