import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from fake_core import Script
from fakes import FakeSummarizer
from smoke_edits import OWN_NOTES, step_edited
from smoke_harness import (
    Change,
    Controllers,
    Room,
    Transcribing,
    Unfaithful,
    outside_for,
    run,
    summarizing,
    unfaithful_store,
)
from smoke_support import Outside

from pyscribe.domain.notes import RunNotes
from pyscribe.domain.transcript import Transcript
from pyscribe.engine.api import Done
from pyscribe.storage.settings import Settings
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.services import Services


def _unchanged(services: Services, settings: Settings) -> tuple[Services, Settings]:
    return services, settings


def _nothing(_controller: AppController) -> None:
    pass


def told_once_summarized(
    tmp_path: Path, change: Change = _unchanged, then: Callable[[AppController], None] = _nothing
) -> Outside:
    ended = threading.Event()

    def listen(controller: AppController) -> None:
        def look() -> None:
            for view in controller.runs.views():
                if view.notes.summary or controller.automatic.problem(view.id, None):
                    ended.set()

        controller.guard.when_changed(look)
        then(controller)

    return outside_for(tmp_path, Controllers(change, listen), Room(first=[ended]))


def test_an_edited_recording_passes(tmp_path: Path) -> None:
    run(tmp_path, step_edited, told_once_summarized(tmp_path))


def by_another_model(transcript: Transcript) -> Script:
    return (Done(transcript.model_copy(update={"model": "german-turbo"})),)


def from_the_start(transcript: Transcript) -> Script:
    first, *others = transcript.utterances
    heard = (first.model_copy(update={"start": 0.0}), *others)
    return (Done(transcript.model_copy(update={"utterances": heard})),)


@pytest.mark.parametrize(
    ("transcribing", "failure"),
    [
        (Transcribing(script=by_another_model), "the model chosen for this once did not write"),
        (Transcribing(script=from_the_start), "a part left out was transcribed"),
    ],
    ids=["model", "part left out"],
)
def test_a_transcription_that_ignores_what_was_chosen_fails(
    tmp_path: Path, transcribing: Transcribing, failure: str
) -> None:
    outside = replace(told_once_summarized(tmp_path), local_runner=transcribing)

    with pytest.raises(AssertionError, match=failure):
        run(tmp_path, step_edited, outside)


def not_logged_in(services: Services, settings: Settings) -> tuple[Services, Settings]:
    summarizer = FakeSummarizer(error="Not logged in")
    return replace(services, summarizer=summarizer, stop_summaries=lambda: None), settings


def test_an_automatic_summary_that_fails_is_reported_with_its_reason(tmp_path: Path) -> None:
    outside = told_once_summarized(tmp_path, not_logged_in)

    with pytest.raises(AssertionError, match="the automatic summary was not written: Not logged"):
        run(tmp_path, step_edited, outside)


def test_a_text_without_the_summary_fails(tmp_path: Path) -> None:
    outside = told_once_summarized(tmp_path, summarizing(Notes("Plan", "Nothing")))

    with pytest.raises(AssertionError, match="the text lacks the summary"):
        run(tmp_path, step_edited, outside)


def forget_own_notes(notes: RunNotes) -> RunNotes:
    return notes.model_copy(update={"user_notes": ""})


@pytest.mark.parametrize(
    ("unfaithful", "failure"),
    [
        (Unfaithful(notes_read=forget_own_notes), "the user's own notes were not kept"),
        (Unfaithful(audio_size=1), "the rule left the audio of a transcribed recording"),
    ],
    ids=["own notes", "rule"],
)
def test_a_folder_that_keeps_the_wrong_thing_fails(
    tmp_path: Path, unfaithful: Unfaithful, failure: str
) -> None:
    outside = replace(told_once_summarized(tmp_path), store=unfaithful_store(unfaithful))

    with pytest.raises(AssertionError, match=failure):
        run(tmp_path, step_edited, outside)


def test_saved_audio_that_holds_the_part_left_out_fails(tmp_path: Path) -> None:
    def take_the_part_back(controller: AppController) -> None:
        def look() -> None:
            for view in controller.runs.views():
                if view.notes.user_notes == OWN_NOTES and view.info and view.info.cuts:
                    controller.cuts.save(view.id, (), before=view.info.cuts)

        controller.guard.when_changed(look)

    outside = told_once_summarized(tmp_path, then=take_the_part_back)

    with pytest.raises(AssertionError, match="the saved audio lasts"):
        run(tmp_path, step_edited, outside)
