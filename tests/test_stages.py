from dataclasses import replace
from datetime import timedelta
from itertools import product

import pytest
from stage_views import NOW, stage_view

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import Export
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.stages import StageState, stage_states
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.step_text import Moment, Part, StepText, step_texts


@pytest.mark.parametrize(
    ("view", "states"),
    [
        (stage_view(), ("done", "next", "pending", "pending", "pending")),
        (stage_view(transcribed=True), ("done", "done", "next", "pending", "pending")),
        (stage_view(transcribed=True, summary=True), ("done", "done", "done", "next", "pending")),
        (
            stage_view(transcribed=True, summary=True, exported=True, audio_deleted=True),
            ("done", "done", "done", "done", "done"),
        ),
        (stage_view(job=JobState.QUEUED), ("done", "running", "pending", "pending", "pending")),
        (stage_view(job=JobState.RUNNING), ("done", "running", "pending", "pending", "pending")),
        (stage_view(job=JobState.FAILED), ("done", "failed", "pending", "pending", "pending")),
        (stage_view(job=JobState.CANCELLED), ("done", "next", "pending", "pending", "pending")),
        (
            stage_view(job=JobState.RUNNING, transcribed=True, summary=True),
            ("done", "running", "done", "pending", "pending"),
        ),
        (
            stage_view(recording=RecorderState.RECORDING),
            ("recording", "pending", "pending", "pending", "pending"),
        ),
        (
            stage_view(recording=RecorderState.PAUSED),
            ("paused", "pending", "pending", "pending", "pending"),
        ),
        (stage_view(readable=False), ("failed", "pending", "pending", "pending", "pending")),
    ],
)
def test_each_step_shows_how_far_the_recording_got(
    view: RunView, states: tuple[StageState, ...]
) -> None:
    assert stage_states(view, summarizing=False) == states


def test_a_summary_being_written_is_running() -> None:
    view = stage_view(transcribed=True)

    assert stage_states(view, summarizing=True) == ("done", "done", "running", "pending", "pending")


def test_at_most_one_step_is_next_and_only_while_nothing_else_happens() -> None:
    jobs = [None, *JobState]
    recordings = [None, *RecorderState]
    for job, transcribed, summary, exported, recording, summarizing in product(
        jobs, [True, False], [True, False], [True, False], recordings, [True, False]
    ):
        view = stage_view(
            job=job,
            transcribed=transcribed,
            summary=summary,
            exported=exported,
            recording=recording,
        )
        states = stage_states(view, summarizing=summarizing)
        busy = {"running", "failed", "recording", "paused"} & set(states)
        assert states.count("next") <= (0 if busy else 1), (view, states)
        assert states[4] != "next"


SETTINGS = Settings()
AT_NOW = Moment(NOW, 0.0)


def test_a_note_saved_before_the_summary_or_transcript_changed_is_saved_again() -> None:
    saved = stage_view(transcribed=True, summary=True, exported=True)
    early = Export(folder="notes", at=NOW - timedelta(hours=1))
    rewritten = replace(saved, notes=saved.notes.model_copy(update={"exported": early}))
    retranscribed = replace(
        saved,
        status=JobStatus(state=JobState.DONE, finished_at=NOW + timedelta(minutes=5)),
    )

    assert stage_states(saved, summarizing=False)[3] == "done"
    assert stage_states(rewritten, summarizing=False)[3] == "next"
    assert stage_states(retranscribed, summarizing=False)[3] == "next"
    assert step_texts(
        rewritten, stage_states(rewritten, summarizing=False), None, SETTINGS, AT_NOW
    )[3] == StepText("Export", (Part("", "Up next"),))
