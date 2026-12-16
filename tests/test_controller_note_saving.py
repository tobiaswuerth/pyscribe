import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import override

import pytest
from controller_harness import (
    fakes_of,
    notes_folder,
    rebuilt,
    running_controller,
    summarized_run,
    transcribed_run,
)
from fakes import FakeClock
from hang_guards import WAIT_S
from samples import NOW

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import RunNotes, note_recording
from pyscribe.storage.runs import RunStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.notes import NoteExistsError


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


class _NotesDiskFull(RunStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.full = False

    @override
    def save_notes(self, run_id: str, notes: RunNotes) -> None:
        if self.full:
            msg = "No space left on the device"
            raise OSError(msg)
        super().save_notes(run_id, notes)


def test_a_note_whose_saving_cannot_be_recorded_is_not_written(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Texts")
    run_id = summarized_run(controller)
    store = _NotesDiskFull(controller._s.store.folders.root)
    full = rebuilt(replace(controller._s, store=store))
    store.full = True

    with pytest.raises(OSError, match="No space left"):
        full.notes.save(run_id, folder=folder, note_format="text")

    assert list(folder.iterdir()) == []
    store.full = False
    saved = full.notes.save(run_id, folder=folder, note_format="text")
    assert saved.name == "20261126 - Plan.txt"


def test_a_text_note_saved_again_through_another_spelling_of_its_folder_replaces_itself(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Texts")
    run_id = summarized_run(controller)
    first = controller.notes.save(run_id, folder=folder, note_format="text")

    again = controller.notes.save(
        run_id, folder=folder / ".." / folder.name, note_format="text", replace=True
    )

    assert again.resolve() == first.resolve()
    assert [p.name for p in folder.iterdir()] == [first.name]


def test_a_note_that_cannot_be_written_leaves_no_record_of_it(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Texts")
    run_id = summarized_run(controller)
    saved = controller.notes.save(run_id, folder=folder, note_format="text")
    before = controller.runs.notes(run_id).exports
    saved.unlink()
    saved.mkdir()  # in the way, as a file another program holds would be
    later = rebuilt(replace(controller._s, now=lambda: NOW + timedelta(hours=1)))

    with pytest.raises(InvalidTransitionError, match="could not be written"):
        later.notes.save(run_id, folder=folder, note_format="text", replace=True)

    assert later.runs.notes(run_id).exports == before


def test_a_text_note_keeps_a_file_of_its_name_that_is_not_its_own(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Texts")
    run_id = summarized_run(controller)
    (folder / "20261126 - Plan.txt").write_text("mine", encoding="utf-8")

    saved = controller.notes.save(run_id, folder=folder, note_format="text")

    assert saved.name == "20261126 - Plan (2).txt"
    assert (folder / "20261126 - Plan.txt").read_text(encoding="utf-8") == "mine"
    saved.write_text("added by hand", encoding="utf-8")
    with pytest.raises(NoteExistsError):
        controller.notes.save(run_id, folder=folder, note_format="text")
    assert saved.read_text(encoding="utf-8") == "added by hand"
    controller.notes.save(run_id, folder=folder, note_format="text", replace=True)
    assert saved.read_text(encoding="utf-8") == controller.notes.text(run_id)


def test_a_text_note_never_replaces_another_recordings_note(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Texts")
    first, second = summarized_run(controller), summarized_run(controller, "moves to April")
    kept = controller.notes.save(first, folder=folder, note_format="text")

    saved = controller.notes.save(second, folder=folder, note_format="text")

    assert (kept.name, saved.name) == ("20261126 - Plan.txt", "20261126 - Plan (2).txt")
    assert kept.read_text(encoding="utf-8") == controller.notes.text(first)
    assert saved.read_text(encoding="utf-8") == controller.notes.text(second)


def test_a_text_note_keeps_a_file_of_its_name_in_another_folder(
    controller: AppController, tmp_path: Path
) -> None:
    first, second = notes_folder(tmp_path, "Texts"), notes_folder(tmp_path, "Other")
    run_id = summarized_run(controller)
    controller.notes.save(run_id, folder=first, note_format="text")
    (second / "20261126 - Plan.txt").write_text("mine", encoding="utf-8")

    saved = controller.notes.save(run_id, folder=second, note_format="text")

    assert saved.name == "20261126 - Plan (2).txt"
    assert (second / "20261126 - Plan.txt").read_text(encoding="utf-8") == "mine"


def test_a_text_note_stays_its_own_after_a_markdown_one_and_in_each_folder(
    controller: AppController, tmp_path: Path
) -> None:
    first, second = notes_folder(tmp_path, "Texts"), notes_folder(tmp_path, "Other")
    run_id = summarized_run(controller)
    in_first = controller.notes.save(run_id, folder=first, note_format="text")
    controller.notes.save(run_id, folder=first)
    controller.notes.save(run_id, folder=second, note_format="text")

    with pytest.raises(NoteExistsError):
        controller.notes.save(run_id, folder=first, note_format="text")

    assert sorted(p.name for p in first.iterdir()) == ["20261126 - Plan.md", in_first.name]


def test_a_folder_that_goes_once_the_note_is_in_it_fails_nothing(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Gone soon")
    run_id = transcribed_run(controller)

    def remove() -> None:
        for note in folder.iterdir():
            note.unlink()
        folder.rmdir()

    fakes_of(controller).store.switches.after_save_notes = remove

    saved = controller.notes.save(run_id, folder=folder)

    exported = controller.runs.notes(run_id).exported
    assert exported is not None
    assert exported.file == saved.name


def test_a_note_that_cannot_be_written_says_so_in_words(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Texts")
    run_id = summarized_run(controller)
    saved = controller.notes.save(run_id, folder=folder, note_format="text")
    saved.unlink()
    saved.mkdir()

    with pytest.raises(
        InvalidTransitionError, match=r"^20261126 - Plan\.txt could not be written in "
    ):
        controller.notes.save(run_id, folder=folder, note_format="text", replace=True)


def test_no_note_is_written_while_the_recordings_folder_moves(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Meetings")
    run_id = transcribed_run(controller)

    with controller.guard.moving(), pytest.raises(InvalidTransitionError):
        controller.notes.save(run_id, folder=folder)

    assert list(folder.iterdir()) == []
    assert controller.runs.notes(run_id).exported is None


def test_notes_of_one_name_saved_at_once_each_keep_a_file_of_their_own(
    controller: AppController, tmp_path: Path
) -> None:
    for attempt in range(8):
        folder = notes_folder(tmp_path, f"race {attempt}")
        runs = [transcribed_run(controller) for _ in range(3)]
        start = threading.Barrier(len(runs))

        def save(run_id: str, folder: Path = folder, start: threading.Barrier = start) -> None:
            start.wait(timeout=WAIT_S)
            controller.notes.save(run_id, folder=folder)

        workers = [threading.Thread(target=save, args=(run_id,)) for run_id in runs]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=WAIT_S)
            assert not worker.is_alive()

        owners = [note_recording(p.read_text(encoding="utf-8")) for p in folder.iterdir()]
        assert sorted(owner or "" for owner in owners) == sorted(runs)


def test_changes_to_a_recordings_notes_made_at_once_are_all_kept(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Meetings")
    for _ in range(12):
        run_id = transcribed_run(controller)
        start = threading.Barrier(4)

        def changing(
            change: Callable[[], object], start: threading.Barrier = start
        ) -> Callable[[], None]:
            def run() -> None:
                start.wait(timeout=WAIT_S)
                change()

            return run

        changes: list[Callable[[], object]] = [
            partial(controller.actions.set_title, run_id, "Plan"),
            partial(controller.several.set_archived, [run_id], archived=True),
            partial(controller.notes.save, run_id, folder=folder, replace=True),
            partial(controller.summaries.summarize, run_id),
        ]
        workers = [threading.Thread(target=changing(change)) for change in changes]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=WAIT_S)
            assert not worker.is_alive()

        notes = controller.runs.notes(run_id)
        assert (notes.title, notes.archived) == ("Plan", True)
        assert notes.summary is not None
        assert notes.exported is not None
