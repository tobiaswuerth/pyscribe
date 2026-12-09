"""Several recordings at once, and notes saved as files."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import (
    corrupt,
    recorded_run,
    running_controller,
    summarizer,
    transcribed_run,
)
from fakes import (
    FakeClock,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.storage.runs import RunStoreError
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.notes import NOTE_NUMBERS, NoteExistsError


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_an_unreadable_notes_file_is_found_before_claude_is_paid(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    corrupt(controller, run_id, "notes.json")

    with pytest.raises(RunStoreError) as raised:
        controller.summaries.summarize(run_id)

    assert summarizer(controller).calls == []
    message = str(raised.value)
    assert "notes.json" in message
    assert str(controller.runs.run_dir(run_id)) in message
    assert "fix or delete it" in message
    assert "validation" not in message
    with pytest.raises(RunStoreError, match=r"notes\.json"):
        controller.actions.set_title(run_id, "Weekly sync")
    with pytest.raises(RunStoreError, match=r"notes\.json"):
        controller.notes.markdown(run_id)


def test_each_action_on_several_skips_the_recordings_it_does_not_suit(
    controller: AppController,
) -> None:
    transcribed = transcribed_run(controller)
    recorded = recorded_run(controller)
    controller.actions.delete_audio(transcribed)

    assert controller.several.transcribe([transcribed]).skipped == (
        (transcribed, "It has a transcript already; transcribe it again on its own."),
    )
    assert controller.several.delete_audio([transcribed]).skipped == (
        (transcribed, "Its audio is deleted already."),
    )
    assert controller.several.set_archived([recorded], archived=False).skipped == (
        (recorded, "It is not archived."),
    )
    assert controller.several.set_archived([recorded], archived=True).done == (recorded,)
    assert controller.several.set_archived([recorded], archived=True).skipped == (
        (recorded, "It is archived already."),
    )


def test_a_note_file_needs_a_folder_and_something_to_note(
    controller: AppController, tmp_path: Path
) -> None:
    transcribed = transcribed_run(controller)
    recorded = recorded_run(controller)

    with pytest.raises(InvalidTransitionError, match="Choose a folder for notes first"):
        controller.notes.save(transcribed)
    controller.notes.set_folder(tmp_path)
    with pytest.raises(InvalidTransitionError, match="nothing to note yet"):
        controller.notes.save(recorded)
    path = controller.notes.save(transcribed)
    with pytest.raises(NoteExistsError) as there:
        controller.notes.save(transcribed)

    assert there.value.path == path
    assert path.parent == tmp_path


def test_two_recordings_with_one_title_on_one_day_get_a_note_each(
    controller: AppController, tmp_path: Path
) -> None:
    controller.notes.set_folder(tmp_path)
    first, second = transcribed_run(controller), transcribed_run(controller)
    controller.actions.set_title(first, "Weekly")
    controller.actions.set_title(second, "Weekly")

    notes = [controller.notes.save(first), controller.notes.save(second)]
    outcome = controller.notes.save_all([first, second])

    assert [path.name for path in notes] == ["20261126 - Weekly.md", "20261126 - Weekly (2).md"]
    assert outcome.done == ()
    assert [why for _, why in outcome.skipped] == [
        f"{path.name} is in {tmp_path} already." for path in notes
    ]
    with pytest.raises(NoteExistsError) as there:
        controller.notes.save(second)
    assert there.value.path == notes[1]


def test_a_note_of_ones_own_under_that_name_is_never_replaced(
    controller: AppController, tmp_path: Path
) -> None:
    controller.notes.set_folder(tmp_path)
    run_id = transcribed_run(controller)
    controller.actions.set_title(run_id, "Weekly")
    own = tmp_path / "20261126 - Weekly.md"
    own.write_text("# Weekly\n\nMy own thoughts.\n", encoding="utf-8")

    saved = controller.notes.save(run_id, replace=True)

    assert saved.name == "20261126 - Weekly (2).md"
    assert own.read_text(encoding="utf-8") == "# Weekly\n\nMy own thoughts.\n"


def test_a_folder_in_the_way_of_a_note_is_left_alone(
    controller: AppController, tmp_path: Path
) -> None:
    controller.notes.set_folder(tmp_path)
    run_id = transcribed_run(controller)
    controller.actions.set_title(run_id, "Weekly")
    (tmp_path / "20261126 - Weekly.md").mkdir()

    assert controller.notes.save(run_id).name == "20261126 - Weekly (2).md"


def test_a_name_that_a_hundred_notes_share_is_refused(
    controller: AppController, tmp_path: Path
) -> None:
    controller.notes.set_folder(tmp_path)
    run_id = transcribed_run(controller)
    controller.actions.set_title(run_id, "Weekly")
    for number in range(1, NOTE_NUMBERS + 1):
        name = "20261126 - Weekly.md" if number == 1 else f"20261126 - Weekly ({number}).md"
        (tmp_path / name).write_text("Not a PyScribe note", encoding="utf-8")

    with pytest.raises(InvalidTransitionError, match="holds 99 notes named like"):
        controller.notes.save(run_id)


def test_a_note_holds_the_summary_and_the_transcript(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = transcribed_run(controller)
    summarizer(controller).notes = Notes("Planung", "## Summary\n\nDas Budget steht.")
    controller.summaries.summarize(run_id)
    controller.notes.set_folder(tmp_path)

    note = controller.notes.save(run_id).read_text(encoding="utf-8")

    assert "Das Budget steht." in note
    assert "zusammen" in note  # a word of the transcript


def test_a_recording_with_nothing_to_note_says_to_transcribe_it(
    controller: AppController, tmp_path: Path
) -> None:
    controller.notes.set_folder(tmp_path)

    with pytest.raises(
        InvalidTransitionError, match=r"^There is nothing to note yet: transcribe it first\.$"
    ):
        controller.notes.save(recorded_run(controller))
