from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_bulk_checks import SUMMARY, button, confirm, press, select_all, transcribed
from ui_harness import Env, add_run, echo_play, element_of, is_enabled, labels_in, page_env, sees

from pyscribe.domain.notes import RunNotes


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


def _notes_in(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.md"))


async def test_the_first_note_saved_asks_for_the_notes_folder(env: Env, tmp_path: Path) -> None:
    vault = tmp_path / "Vault"
    vault.mkdir()
    env.dialogs.folder = vault
    run_id = transcribed(env, 2, title="Weekly sync: plan?")
    await select_all(env, [run_id])

    await press(env, f"export:{run_id}")
    await press(env, f"notes-dir:{run_id}")

    assert env.dialogs.picked_for == ["Folder for notes"]
    note = vault / "20261102 - Weekly sync plan.md"
    assert note.read_text(encoding="utf-8").startswith('---\ntitle: "Weekly sync: plan?"')
    assert env.settings_store.load().notes_dir == vault
    assert env.user.notify.contains(f"Saved {note.name} in {vault}.")


async def test_a_recordings_note_saved_before_is_replaced_only_when_confirmed(
    env: Env, tmp_path: Path
) -> None:
    env.controller.notes.set_folder(tmp_path)
    run_id = transcribed(env, 2, title="Plan")
    note = env.controller.notes.save(run_id)
    added = note.read_text(encoding="utf-8") + "\nWhat I added in Obsidian\n"
    note.write_text(added, encoding="utf-8")
    await select_all(env, [run_id])

    await press(env, f"export:{run_id}")
    await press(env, f"save-md:{run_id}")
    await sees(env.user, "Replace the note?")
    assert note.read_text(encoding="utf-8") == added
    await confirm(env)

    assert "What I added" not in note.read_text(encoding="utf-8")
    assert env.user.notify.contains(f"Saved {note.name}")


async def test_a_note_of_ones_own_with_that_name_is_kept_and_the_new_one_numbered(
    env: Env, tmp_path: Path
) -> None:
    env.controller.notes.set_folder(tmp_path)
    run_id = transcribed(env, 2, title="Plan")
    own = tmp_path / "20261102 - Plan.md"
    own.write_text("What I wrote myself", encoding="utf-8")
    await select_all(env, [run_id])

    await press(env, f"export:{run_id}")
    await press(env, f"save-md:{run_id}")

    assert own.read_text(encoding="utf-8") == "What I wrote myself"
    assert env.user.notify.contains("Saved 20261102 - Plan (2).md")


async def test_no_note_is_saved_when_no_folder_is_chosen(env: Env, tmp_path: Path) -> None:
    run_id = transcribed(env, 2)
    await select_all(env, [run_id])

    await press(env, f"export:{run_id}")
    await press(env, f"notes-dir:{run_id}")

    assert env.dialogs.picked_for == ["Folder for notes"]
    assert env.controller.notes.folder is None
    assert _notes_in(tmp_path) == []


async def test_a_note_that_cannot_be_written_says_why(env: Env, tmp_path: Path) -> None:
    vault = tmp_path / "Vault"
    vault.mkdir()
    env.controller.notes.set_folder(vault)
    vault.rmdir()  # the vault was on a drive that is gone now
    run_id = transcribed(env, 2)
    await select_all(env, [run_id])

    await press(env, f"export:{run_id}")
    await press(env, f"save-md:{run_id}")

    assert not vault.exists()
    assert env.user.notify.contains(str(vault))


async def test_another_notes_folder_can_be_chosen_from_the_menu_and_the_settings(
    env: Env, tmp_path: Path
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    env.controller.notes.set_folder(first)
    run_id = transcribed(env, 2)
    await select_all(env, [run_id])
    await press(env, f"export:{run_id}")
    assert labels_in(env.user, f"save-md:{run_id}") == ["first", "last used"]

    env.dialogs.folder = second
    await press(env, f"notes-dir:{run_id}")
    assert env.controller.notes.folder == second
    env.dialogs.folder = first
    await press(env, "settings")
    await press(env, "notes-dir")

    assert env.controller.notes.folder == first
    assert element_of(env.user, "notes-dir-shown:0", ui.label).text == str(first)


async def test_a_notes_folder_that_does_not_exist_is_refused(env: Env, tmp_path: Path) -> None:
    env.dialogs.folder = tmp_path / "missing"
    await press(env, "settings")

    await press(env, "notes-dir")

    assert env.controller.notes.folder is None
    assert env.user.notify.contains("is not an existing folder")


async def test_the_notes_of_several_are_saved_and_one_there_already_is_kept(
    env: Env, tmp_path: Path
) -> None:
    env.controller.notes.set_folder(tmp_path)
    first, second = transcribed(env, 1, title="Kick-off"), transcribed(env, 2, title="Review")
    recorded = add_run(env, 3).id
    summary_only = add_run(env, 4, notes=RunNotes(title="Notes only", summary=SUMMARY)).id
    (tmp_path / "20261101 - Kick-off.md").write_text("Mine", encoding="utf-8")
    saved_before = env.controller.notes.save(second).read_text(encoding="utf-8") + "\nAdded\n"
    (tmp_path / "20261102 - Review.md").write_text(saved_before, encoding="utf-8")
    await select_all(env, [first, second, recorded, summary_only])
    assert button(env, "bulk-save-notes").text == "Save notes (3)"

    await press(env, "bulk-save-md")

    assert (tmp_path / "20261101 - Kick-off.md").read_text(encoding="utf-8") == "Mine"
    assert (tmp_path / "20261101 - Kick-off (2).md").exists()
    assert (tmp_path / "20261104 - Notes only.md").exists()
    assert (tmp_path / "20261102 - Review.md").read_text(encoding="utf-8") == saved_before
    assert env.user.notify.contains("Saved the notes of 2 recordings in")
    assert env.user.notify.contains("1 recording skipped: 20261102 - Review.md is in")


async def test_the_notes_of_several_go_to_a_folder_named_with_braces(
    env: Env, tmp_path: Path
) -> None:
    folder = tmp_path / "Notes {2024}"
    folder.mkdir()
    env.controller.notes.set_folder(folder)
    first, second = transcribed(env, 1), transcribed(env, 2)
    await select_all(env, [first, second])

    await press(env, "bulk-save-md")

    assert len(_notes_in(folder)) == 2
    assert env.user.notify.contains(f"Saved the notes of 2 recordings in {folder}.")


async def test_saving_the_notes_of_several_asks_for_the_folder_first(
    env: Env, tmp_path: Path
) -> None:
    first, second = transcribed(env, 1), transcribed(env, 2)
    await select_all(env, [first, second])

    await press(env, "bulk-notes-dir")

    assert env.dialogs.picked_for == ["Folder for notes"]
    assert _notes_in(tmp_path) == []


async def test_the_notes_of_several_go_to_the_folder_chosen_in_the_menu(
    env: Env, tmp_path: Path
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    env.controller.notes.set_folder(second)
    env.controller.notes.set_folder(first)
    runs = [transcribed(env, 1, title="One"), transcribed(env, 2, title="Two")]
    await select_all(env, runs)

    await press(env, "bulk-save-md:1")

    assert [p.name for p in _notes_in(second)] == ["20261101 - One.md", "20261102 - Two.md"]
    assert _notes_in(first) == []
    assert env.controller.notes.folder == second


async def test_the_notes_of_several_go_to_a_new_folder_and_it_is_listed_first(
    env: Env, tmp_path: Path
) -> None:
    vault = tmp_path / "Vault"
    vault.mkdir()
    env.dialogs.folder = vault
    runs = [transcribed(env, 1, title="One"), transcribed(env, 2, title="Two")]
    await select_all(env, runs)

    await press(env, "bulk-notes-dir")

    assert len(_notes_in(vault)) == 2
    assert env.controller.notes.folder == vault


async def test_save_notes_is_off_when_none_of_the_selected_has_anything_to_note(env: Env) -> None:
    runs = [add_run(env, 1, audio=10).id, add_run(env, 2, audio=10).id]
    await select_all(env, runs)

    assert button(env, "bulk-save-notes").text == "Save notes (0)"
    assert not is_enabled(env.user, "bulk-save-notes")
