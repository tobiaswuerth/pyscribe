from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from controller_harness import notes_folder
from nicegui import ui
from ui_bulk_checks import press, select_all, transcribed
from ui_checks import open_settings
from ui_harness import Env, echo_play, element_of, has_marker, page_env, sees

from pyscribe.ui.theme import CSS


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_each_notes_folder_is_offered_the_latest_first(env: Env, tmp_path: Path) -> None:
    older, latest = notes_folder(tmp_path, "Project A"), notes_folder(tmp_path, "Project B")
    env.controller.notes.set_folder(older)
    env.controller.notes.set_folder(latest)
    run_id = transcribed(env, 2, title="Plan")
    await select_all(env, [run_id])
    await press(env, f"export:{run_id}")
    await sees(env.user, "Save note as Markdown in")
    await sees(env.user, "Project B")
    await sees(env.user, "Project A")
    await sees(env.user, "Other folder…")
    export = element_of(env.user, f"export:{run_id}", ui.button)
    entries = [
        [label.text for label in item.descendants() if isinstance(label, ui.label)]
        for item in export.descendants()
        if isinstance(item, ui.menu_item)
    ]
    assert entries[2:5] == [["Project B", "last used"], ["Project A"], ["Other folder…"]]

    await press(env, f"save-md:{run_id}:1")

    assert (older / "20261102 - Plan.md").exists()
    assert not (latest / "20261102 - Plan.md").exists()
    assert env.user.notify.contains(f"Saved 20261102 - Plan.md in {older}.")
    assert env.controller.notes.folders == (older, latest)


async def test_another_folder_is_asked_for_saved_in_and_listed(env: Env, tmp_path: Path) -> None:
    listed, other = notes_folder(tmp_path, "Project A"), notes_folder(tmp_path, "Elsewhere")
    env.controller.notes.set_folder(listed)
    run_id = transcribed(env, 2, title="Plan")
    await select_all(env, [run_id])
    env.dialogs.folder = other

    await press(env, f"export:{run_id}")
    await press(env, f"notes-dir:{run_id}")

    assert env.dialogs.picked_for == ["Folder for notes"]
    assert (other / "20261102 - Plan.md").exists()
    assert env.controller.notes.folders == (other, listed)
    await press(env, f"export:{run_id}")
    await sees(env.user, "Elsewhere")


async def test_another_folder_is_listed_only_once_a_note_is_saved_in_it(
    env: Env, tmp_path: Path
) -> None:
    listed, other = notes_folder(tmp_path, "Project A"), notes_folder(tmp_path, "Elsewhere")
    env.controller.notes.set_folder(listed)
    run_id = transcribed(env, 2, title="Plan")
    await select_all(env, [run_id])
    env.dialogs.folder = other

    with env.controller.guard.moving():
        await press(env, f"export:{run_id}")
        await press(env, f"notes-dir:{run_id}")

    assert list(other.iterdir()) == []
    assert env.controller.notes.folders == (listed,)


async def test_folders_of_the_same_name_are_told_apart_by_their_parent(
    env: Env, tmp_path: Path
) -> None:
    first, second = notes_folder(tmp_path, "work/Notes"), notes_folder(tmp_path, "home/Notes")
    env.controller.notes.set_folder(first)
    env.controller.notes.set_folder(second)
    run_id = transcribed(env, 2)
    await select_all(env, [run_id])
    await press(env, f"export:{run_id}")

    await sees(env.user, "home/Notes")
    await sees(env.user, "work/Notes")


async def test_the_settings_list_the_folders_and_take_one_off(env: Env, tmp_path: Path) -> None:
    older, latest = notes_folder(tmp_path, "Project A"), notes_folder(tmp_path, "Project B")
    env.controller.notes.set_folder(older)
    env.controller.notes.set_folder(latest)
    run_id = transcribed(env, 2)
    saved = env.controller.notes.save(run_id)
    await open_settings(env)
    assert element_of(env.user, "notes-dir-shown:0", ui.label).text == str(latest)
    assert element_of(env.user, "notes-dir-shown:1", ui.label).text == str(older)

    await press(env, "forget-notes-dir:0")

    assert env.controller.notes.folders == (older,)
    assert element_of(env.user, "notes-dir-shown:0", ui.label).text == str(older)
    assert not has_marker(env.user, "notes-dir-shown:1")
    assert saved.exists()


async def test_a_long_folder_path_is_shown_whole_wrapping_where_it_must(
    env: Env, tmp_path: Path
) -> None:
    folder = notes_folder(tmp_path, "Customers/Example Corporation/2026/Quarterly planning")
    env.controller.notes.set_folder(folder)

    await open_settings(env)

    shown = element_of(env.user, "notes-dir-shown:0", ui.label)
    assert shown.text == str(folder)
    assert "ps-path" in shown.classes
    assert "ellipsis" not in shown.classes
    assert ".ps-path { overflow-wrap: anywhere; }" in CSS


async def test_a_folder_can_be_added_in_the_settings(env: Env, tmp_path: Path) -> None:
    folder = notes_folder(tmp_path, "Vault")
    env.dialogs.folder = folder
    await open_settings(env)

    await press(env, "notes-dir")

    assert env.controller.notes.folders == (folder,)
    assert element_of(env.user, "notes-dir-shown:0", ui.label).text == str(folder)


async def test_another_folder_not_chosen_after_all_saves_nothing(env: Env, tmp_path: Path) -> None:
    listed = notes_folder(tmp_path, "Project A")
    env.controller.notes.set_folder(listed)
    run_id = transcribed(env, 2, title="Plan")
    await select_all(env, [run_id])
    env.dialogs.folder = None

    await press(env, f"export:{run_id}")
    await press(env, f"notes-dir:{run_id}")

    assert env.dialogs.picked_for == ["Folder for notes"]
    assert list(listed.iterdir()) == []
    assert env.controller.notes.folders == (listed,)
