import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import NOW, notes_folder, rebuilt, running_controller, transcribed_run
from fakes import FakeClock
from hang_guards import WAIT_S

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import Export, Summary
from pyscribe.storage.settings import SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.notes import NOTES_FOLDERS_KEPT, NoteExistsError


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def test_a_folder_notes_are_saved_in_comes_first(controller: AppController, tmp_path: Path) -> None:
    first, second = notes_folder(tmp_path, "Project A"), notes_folder(tmp_path, "Project B")
    run_id = transcribed_run(controller)
    notes = controller.notes

    notes.set_folder(first)
    notes.set_folder(second)
    assert notes.folders == (second, first)

    saved = notes.save(run_id, folder=first)

    assert saved.parent == first
    assert notes.folders == (first, second)
    assert notes.folder == first
    assert rebuilt(controller._s).notes.folders == (first, second)


def test_saving_without_a_folder_uses_the_latest(controller: AppController, tmp_path: Path) -> None:
    first, second = notes_folder(tmp_path, "a"), notes_folder(tmp_path, "b")
    run_id = transcribed_run(controller)
    controller.notes.set_folder(first)
    controller.notes.set_folder(second)

    assert controller.notes.save(run_id).parent == second


def test_the_oldest_folder_drops_off_a_full_list(controller: AppController, tmp_path: Path) -> None:
    folders = [notes_folder(tmp_path, f"v{n}") for n in range(NOTES_FOLDERS_KEPT + 1)]

    for folder in folders:
        controller.notes.set_folder(folder)

    assert controller.notes.folders == tuple(reversed(folders[1:]))


def test_a_folder_is_listed_once_however_it_is_written(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "a")
    controller.notes.set_folder(folder)
    controller.notes.set_folder(folder / "sub" / "..")
    controller.notes.set_folder(Path(f"{folder}/"))

    assert controller.notes.folders == (folder,)


def test_a_folder_taken_off_the_list_keeps_its_notes(
    controller: AppController, tmp_path: Path
) -> None:
    first, second = notes_folder(tmp_path, "a"), notes_folder(tmp_path, "b")
    run_id = transcribed_run(controller)
    controller.notes.set_folder(first)
    saved = controller.notes.save(run_id)
    controller.notes.set_folder(second)

    controller.notes.forget_folder(second)

    assert controller.notes.folders == (first,)
    assert controller.notes.folder == first
    assert saved.exists()


def test_without_folders_on_the_list_the_next_note_asks_for_one(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "a")
    controller.notes.set_folder(folder)

    controller.notes.forget_folder(folder)

    assert controller.notes.folder is None
    assert not rebuilt(controller._s).notes.folders


def test_a_listed_folder_that_is_gone_is_not_made_again(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "moved")
    run_id = transcribed_run(controller)
    controller.notes.set_folder(folder)
    folder.rmdir()

    with pytest.raises(InvalidTransitionError, match="is gone"):
        controller.notes.save(run_id, folder=folder)

    assert not folder.exists()


def test_the_notes_folder_of_pyscribe_2_2_is_the_first_on_the_list(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "vault")
    store = controller._s.settings_store
    stored = json.loads(store.path.read_text(encoding="utf-8"))
    store.path.write_text(json.dumps({**stored, "notes_dir": str(folder)}), encoding="utf-8")

    assert rebuilt(controller._s).notes.folders == (folder,)


def test_pyscribe_2_2_finds_the_latest_folder_where_it_reads_it(
    controller: AppController, tmp_path: Path
) -> None:
    first, second = notes_folder(tmp_path, "a"), notes_folder(tmp_path, "b")
    controller.notes.set_folder(first)
    controller.notes.set_folder(second)

    stored = json.loads(controller._s.settings_store.path.read_text(encoding="utf-8"))

    assert Path(stored["notes_dir"]) == second
    assert SettingsStore(controller._s.settings_store.path).load().notes_dir == second


def test_folders_chosen_at_once_from_several_windows_are_all_kept(
    controller: AppController, tmp_path: Path
) -> None:
    folders = [notes_folder(tmp_path, f"w{n}") for n in range(6)]
    start = threading.Barrier(len(folders))

    def choose(folder: Path) -> None:
        start.wait(timeout=WAIT_S)
        controller.notes.set_folder(folder)

    workers = [threading.Thread(target=choose, args=(folder,)) for folder in folders]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=WAIT_S)
        assert not worker.is_alive()

    assert set(controller.notes.folders) == set(folders)
    assert set(rebuilt(controller._s).notes.folders) == set(folders)


def test_a_folder_is_taken_off_the_list_however_it_is_written(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "a")
    controller.notes.set_folder(folder)

    controller.notes.forget_folder(folder / "sub" / "..")

    assert controller.notes.folders == ()


def test_a_hand_edited_list_of_folders_is_offered_cleaned(
    controller: AppController, tmp_path: Path
) -> None:
    folders = [notes_folder(tmp_path, f"v{n}") for n in range(NOTES_FOLDERS_KEPT + 2)]
    latest = notes_folder(tmp_path, "chosen-in-2.2")
    listed = [str(folders[0]), "", "relative/folder", str(folders[0]), *map(str, folders[1:])]
    store = controller._s.settings_store
    stored = json.loads(store.path.read_text(encoding="utf-8"))
    stored |= {"notes_dirs": listed, "notes_dir": str(latest)}
    store.path.write_text(json.dumps(stored), encoding="utf-8")

    offered = rebuilt(controller._s).notes.folders

    assert offered == (latest, *folders[: NOTES_FOLDERS_KEPT - 1])


def test_a_saved_note_records_its_folder_format_and_time_for_good(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Meetings")
    run_id = transcribed_run(controller)
    assert controller.runs.notes(run_id).exported is None

    controller.notes.save(run_id, folder=folder)

    exported = Export(folder=str(folder), format="markdown", at=NOW)
    assert controller.runs.notes(run_id).exported == exported
    assert rebuilt(controller._s).runs.notes(run_id).exported == exported


def _summarized(controller: AppController) -> str:
    run_id = transcribed_run(controller)
    summary = Summary(
        markdown="## Decisions\n\n- **Calendar sync** moves to March.\n", model="haiku", created=NOW
    )
    controller._s.store.save_notes(
        run_id,
        controller.runs.notes(run_id).model_copy(update={"title": "Plan", "summary": summary}),
    )
    return run_id


def test_a_note_saved_as_text_holds_no_markdown(controller: AppController, tmp_path: Path) -> None:
    folder = notes_folder(tmp_path, "Texts")
    run_id = _summarized(controller)

    saved = controller.notes.save(run_id, folder=folder, note_format="text")

    assert saved.name == "20261126 - Plan.txt"
    text = saved.read_text(encoding="utf-8")
    assert text == controller.notes.text(run_id)
    assert text.startswith("Plan\n")
    assert "Decisions\n\n- Calendar sync moves to March." in text
    assert "Speaker 2 \u00b7 00:00:02\nGr\u00fcezi" in text
    assert "#" not in text
    assert "**" not in text
    assert "---" not in text
    assert controller.runs.notes(run_id).exported == Export(
        folder=str(folder), format="text", at=NOW
    )
    assert folder not in controller.notes.folders


def test_a_text_note_of_that_name_is_replaced_only_when_asked(
    controller: AppController, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Texts")
    run_id = _summarized(controller)
    (folder / "20261126 - Plan.txt").write_text("mine", encoding="utf-8")

    with pytest.raises(NoteExistsError):
        controller.notes.save(run_id, folder=folder, note_format="text")
    assert (folder / "20261126 - Plan.txt").read_text(encoding="utf-8") == "mine"

    controller.notes.save(run_id, folder=folder, note_format="text", replace=True)
    assert (folder / "20261126 - Plan.txt").read_text(encoding="utf-8") != "mine"
