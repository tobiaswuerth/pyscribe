from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    is_listed,
    item_text,
    long_transcript,
    marked,
    page_env,
    reload_folder,
    sees,
    settle,
    start_recording,
    transcribed_recording,
    until,
)

from pyscribe.domain.notes import RunNotes

CTRL = {"ctrlKey": True}
CMD = {"metaKey": True}
SHIFT = {"shiftKey": True}


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def _reload(env: Env) -> None:
    reload_folder(env.user)
    await settle(env)


async def _click(env: Env, run_id: str, keys: dict[str, bool] | None = None) -> None:
    entry = env.user.find(marker=f"run:{run_id}")
    if keys is None:
        entry.click()
    else:
        entry.trigger("click", keys)
    await settle(env)


def _counts(env: Env, run_id: str) -> str:
    return str(element_of(env.user, f"counts:{run_id}", ui.label).text)


def _marked(env: Env, *run_ids: str) -> list[str]:
    return [
        run_id
        for run_id in run_ids
        if "selected" in element_of(env.user, f"run:{run_id}", ui.element).classes
    ]


def _bulk_title(env: Env) -> str:
    return str(element_of(env.user, "bulk-count", ui.label).text)


def _shown(env: Env, *run_ids: str) -> list[str]:
    return [run_id for run_id in run_ids if has_marker(env.user, f"title:{run_id}")]


async def _three(env: Env) -> list[str]:
    ids = [add_run(env, day).id for day in (1, 2, 3)]
    await _reload(env)
    env.user.find(marker=f"run:{ids[-1]}").click()
    await settle(env)
    return ids[::-1]


async def test_only_a_transcribed_recording_shows_its_number_of_speakers(env: Env) -> None:
    transcribed = add_run(env, 3, transcript=long_transcript(), status=done_status())
    recorded = add_run(env, 2)
    await _reload(env)

    assert _counts(env, transcribed.id) == "2"
    assert element_of(env.user, f"counts:{transcribed.id}", ui.label).props["title"] == "2 speakers"
    assert not has_marker(env.user, f"counts:{recorded.id}")


async def test_a_recording_shows_its_counts_once_it_is_transcribed(env: Env) -> None:
    run_id = await transcribed_recording(env)

    await until(env, lambda: has_marker(env.user, f"counts:{run_id}"))
    assert _counts(env, run_id) == "1"
    assert element_of(env.user, f"counts:{run_id}", ui.label).props["title"] == "1 speaker"


async def test_an_archived_recording_leaves_the_list_until_the_archived_are_shown(
    env: Env,
) -> None:
    newest, older, _ = await _three(env)
    await _click(env, older)

    env.user.find(marker=f"more:{older}").click()
    env.user.find(marker=f"archive:{older}").click()
    await settle(env)

    assert env.store.load_notes(older).archived
    assert not is_listed(env.user, older)
    env.user.find(marker=f"more:{older}").click()
    await sees(env.user, "Unarchive")
    assert element_of(env.user, "show-archived", ui.button).text == "Archived  1"
    env.user.find(marker="show-archived").click()
    await settle(env)
    assert is_listed(env.user, older)
    assert [e.text for e in env.user.find(kind=ui.label, content="Archived").elements] == [
        "Archived"
    ]

    env.user.find(marker=f"more:{older}").click()
    env.user.find(marker=f"archive:{older}").click()
    await settle(env)

    assert not env.store.load_notes(older).archived
    assert not has_marker(env.user, "show-archived")
    assert is_listed(env.user, newest)


async def test_a_finished_recordings_context_menu_offers_what_its_more_menu_does(env: Env) -> None:
    older, newer = add_run(env, 1).id, add_run(env, 2).id
    live = await start_recording(env)
    assert not has_marker(env.user, f"list-menu:{live}")
    context = marked(env.user, f"list-menu:{older}", ui.context_menu)
    assert context in element_of(env.user, f"run:{older}", ui.element).descendants()
    await _click(env, older)
    more = element_of(env.user, f"more:{older}", ui.button)
    offered = [
        [item_text(item) for item in menu.descendants() if isinstance(item, ui.menu_item)]
        for menu in (context, more)
    ]
    assert offered == [["Show in folder", "Archive", "Delete recording…"]] * 2

    env.user.find(marker=f"list-show-folder:{older}").click()
    await settle(env)
    assert env.dialogs.opened == [str(env.controller.runs.run_dir(older))]
    env.user.find(marker=f"list-archive:{older}").click()
    await until(env, lambda: env.store.load_notes(older).archived)
    env.user.find(marker=f"list-delete:{newer}").click()
    await sees(env.user, "goes with its audio, transcript and summary")


async def test_the_archived_recordings_are_set_apart_by_a_line(env: Env) -> None:
    add_run(env, 1, notes=RunNotes(archived=True))
    add_run(env, 2)
    reload_folder(env.user)
    await settle(env)

    env.user.find(marker="show-archived").click()
    await settle(env)

    assert "ps-divided" in element_of(env.user, "archived-head", ui.label).classes


async def test_a_list_of_archived_recordings_only_says_so(env: Env) -> None:
    run_id = add_run(env, 1, notes=RunNotes(archived=True)).id
    await _reload(env)

    await sees(env.user, "Every recording is archived.")
    assert not is_listed(env.user, run_id)


async def test_a_window_opens_on_the_newest_recording_that_is_not_archived(env: Env) -> None:
    listed = add_run(env, 2).id
    archived = add_run(env, 3, notes=RunNotes(archived=True)).id

    await env.user.open("/")
    await settle(env)

    assert _shown(env, listed, archived) == [listed]


async def test_ctrl_click_selects_several_and_shows_what_can_be_done_to_them(env: Env) -> None:
    newest, older, oldest = await _three(env)

    await _click(env, oldest, CTRL)

    assert _marked(env, newest, older, oldest) == [newest, oldest]
    assert _bulk_title(env) == "2 recordings selected"
    assert _shown(env, newest, older, oldest) == []
    await _click(env, oldest, CTRL)
    assert _marked(env, newest, older, oldest) == [newest]
    assert _shown(env, newest, older, oldest) == [newest]


async def test_cmd_click_selects_several_on_a_mac(env: Env) -> None:
    newest, older, _ = await _three(env)

    await _click(env, older, CMD)

    assert _marked(env, newest, older) == [newest, older]


async def test_the_last_selected_recording_stays_selected_on_ctrl_click(env: Env) -> None:
    newest, *_ = await _three(env)

    await _click(env, newest, CTRL)

    assert _marked(env, newest) == [newest]
    assert _shown(env, newest) == [newest]


async def test_shift_click_selects_the_range_from_the_recording_clicked_before(env: Env) -> None:
    newest, older, oldest = await _three(env)
    await _click(env, oldest)

    await _click(env, newest, SHIFT)

    assert _marked(env, newest, older, oldest) == [newest, older, oldest]
    assert _bulk_title(env) == "3 recordings selected"


async def test_shift_click_after_the_shown_recording_was_archived_selects_just_that_one(
    env: Env,
) -> None:
    newest, older, oldest = await _three(env)
    env.user.find(marker=f"archive:{newest}").click()
    await settle(env)

    await _click(env, oldest, SHIFT)

    assert _marked(env, older, oldest) == [oldest]
    assert _shown(env, newest, older, oldest) == [oldest]


async def test_shift_click_on_a_recording_another_window_deleted_selects_no_range(
    env: Env,
) -> None:
    newest, older, oldest = await _three(env)
    await _click(env, newest)
    env.page.w.state.views = [v for v in env.page.w.state.views if v.id != oldest]

    await _click(env, oldest, SHIFT)

    assert _marked(env, newest, older) == []


async def test_clearing_the_selection_keeps_the_recording_clicked_last(env: Env) -> None:
    newest, older, oldest = await _three(env)
    await _click(env, older, CTRL)
    await _click(env, oldest, CTRL)

    env.user.find(marker="bulk-clear").click()
    await settle(env)

    assert _marked(env, newest, older, oldest) == [oldest]
    assert _shown(env, newest, older, oldest) == [oldest]


async def test_clearing_after_the_last_clicked_was_taken_out_keeps_the_first(env: Env) -> None:
    newest, older, oldest = await _three(env)
    await _click(env, older, CTRL)
    await _click(env, oldest, CTRL)
    await _click(env, oldest, CTRL)

    env.user.find(marker="bulk-clear").click()
    await settle(env)

    assert _shown(env, newest, older, oldest) == [newest]


async def test_a_search_that_leaves_one_of_several_selected_shows_it(env: Env) -> None:
    newest, older, _ = await _three(env)
    env.store.save_notes(older, RunNotes(title="Budget"))
    await _reload(env)
    await _click(env, older, CTRL)

    await env.page.listing.search("Budget")
    await settle(env)

    assert not has_marker(env.user, "bulk")
    assert _shown(env, newest, older) == [older]
    assert not is_listed(env.user, newest)


async def test_hiding_the_archived_again_keeps_the_recording_clicked_first_shown(
    env: Env,
) -> None:
    first = add_run(env, 1, notes=RunNotes(archived=True)).id
    second = add_run(env, 2, notes=RunNotes(archived=True)).id
    await _reload(env)
    env.user.find(marker="show-archived").click()
    await settle(env)
    await _click(env, second)
    await _click(env, first, SHIFT)
    assert _bulk_title(env) == "2 recordings selected"

    env.user.find(marker="show-archived").click()
    await settle(env)

    assert not has_marker(env.user, "bulk")
    assert _shown(env, first, second) == [second]


async def test_a_reload_keeps_several_selected_that_are_still_listed(env: Env) -> None:
    newest, older, oldest = await _three(env)
    await _click(env, older, CTRL)
    await _click(env, oldest, CTRL)

    env.store.folders.delete(newest)
    await _reload(env)

    assert _marked(env, older, oldest) == [older, oldest]
    assert _bulk_title(env) == "2 recordings selected"


async def test_a_reload_that_leaves_one_of_several_selected_shows_it(env: Env) -> None:
    newest, older, oldest = await _three(env)
    await _click(env, older, CTRL)

    env.store.folders.delete(newest)
    await _reload(env)

    assert _shown(env, older, oldest) == [older]


async def test_a_reload_that_leaves_none_of_several_selected_shows_the_next(env: Env) -> None:
    newest, older, oldest = await _three(env)
    await _click(env, older, CTRL)

    env.store.folders.delete(newest)
    env.store.folders.delete(older)
    await _reload(env)

    assert _shown(env, oldest) == [oldest]


async def test_a_reload_with_nothing_left_shows_the_welcome(env: Env) -> None:
    ids = await _three(env)
    await _click(env, ids[1], CTRL)

    for run_id in ids:
        env.store.folders.delete(run_id)
    await _reload(env)

    await sees(env.user, "Ready to record")
