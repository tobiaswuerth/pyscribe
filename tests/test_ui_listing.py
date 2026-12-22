import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import override

import pytest
from fake_services import Hold
from hang_guards import poll
from nicegui import ui
from nicegui.testing.user import User
from samples import MIC, NOW
from ui_checks import old_runs
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    hides,
    is_listed,
    page_env,
    reload_folder,
    sees,
    settle,
    start_recording,
    until,
)

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.file_names import INFO_FILE
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.settings_folder import LTR_MARK


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_every_recording_that_is_not_archived_is_listed(env: Env) -> None:
    ids = old_runs(env, 25)
    reload_folder(env.user)
    await settle(env)

    assert _shown_runs(env.user, ids) == ids
    assert not has_marker(env.user, "show-archived")


async def test_an_unreadable_entry_is_listed_with_its_problem(env: Env) -> None:
    user = env.user
    run_id, path = env.store.folders.create(NOW)
    (path / INFO_FILE).write_text("{broken", encoding="utf-8")
    reload_folder(user)
    await settle(env)

    user.find(marker=f"run:{run_id}").click()
    await settle(env)

    await sees(user, f"{INFO_FILE} in")
    await sees(user, "cannot be read")
    labels = [e for e in user.find(run_id).elements if type(e) is ui.label and e.text == run_id]
    assert len(labels) == 2
    assert element_of(user, f"title:{run_id}", ui.input).props["placeholder"] == run_id


@pytest.mark.parametrize("created", ["0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z"])
async def test_a_recording_dated_when_no_computer_ran_leaves_the_others_shown(
    env: Env, created: str
) -> None:
    fine, odd = add_run(env, 1), add_run(env, 2)
    file = env.store.folders.run_dir(odd.id) / INFO_FILE
    stored = json.loads(file.read_text(encoding="utf-8")) | {"created": created}
    file.write_text(json.dumps(stored), encoding="utf-8")
    reload_folder(env.user)
    await settle(env)

    env.user.find(marker=f"run:{odd.id}").click()
    await settle(env)

    await sees(env.user, "A date lies between the years 1970 and 3000.")
    assert has_marker(env.user, f"run:{fine.id}")


async def test_a_folder_that_cannot_be_listed_is_explained(env: Env) -> None:
    env.store.switches.runs_error = OSError("folder unreadable")

    reload_folder(env.user)
    await settle(env)

    await until(env, lambda: env.user.notify.contains("folder unreadable"))
    await hides(env.user, "Nothing recorded yet")


async def test_selecting_a_recording_reads_that_recording_only(env: Env) -> None:
    """The cost driver: recordings read from disk; the detail pane needs only the selected one."""
    ids = old_runs(env, 20)
    reload_folder(env.user)
    await settle(env)
    env.store.switches.info_loads.clear()
    env.user.find(marker=f"run:{ids[-2]}").click()
    await settle(env)

    assert set(env.store.switches.info_loads) == {ids[-2]}
    assert len(env.store.switches.info_loads) <= 2


class _Counted(list[RunView]):
    def __init__(self, views: list[RunView]) -> None:
        super().__init__(views)
        self.passes = 0

    @override
    def __iter__(self) -> Iterator[RunView]:
        self.passes += 1
        return super().__iter__()


async def test_the_live_figures_move_without_going_through_the_list(env: Env) -> None:
    """The cost driver: passes over every recording, five times a second while a job runs."""
    ids = old_runs(env, 20)
    reload_folder(env.user)
    await settle(env)
    live = await start_recording(env)
    state = env.page.w.state
    state.views = counted = _Counted(state.views)

    def figures(progress: float, clock: str) -> list[str]:
        status = JobStatus(state=JobState.RUNNING, stage="Transcribing", progress=progress)
        env.page.run_list.update_figures({ids[0]: status}, clock)
        return [element_of(env.user, f"status:{i}", ui.label).text for i in (ids[0], live)]

    assert figures(0.25, "0:01") == ["25%", "0:01"]
    assert figures(0.5, "0:02") == ["50%", "0:02"]
    assert counted.passes == 0
    env.user.find(marker="stop").click()
    await settle(env)


async def _open_settings(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle(env)


def _shown_runs(user: User, ids: list[str]) -> list[str]:
    return [run_id for run_id in ids if is_listed(user, run_id)]


async def test_selecting_a_recording_does_not_rebuild_or_reread_the_list(env: Env) -> None:
    user = env.user
    ids = old_runs(env, 5)
    await user.open("/")
    rows = {run_id: element_of(user, f"run:{run_id}", ui.element) for run_id in ids}
    env.store.switches.listing_threads.clear()

    user.find(marker=f"run:{ids[0]}").click()
    await settle(env)

    assert all(element_of(user, f"run:{run_id}", ui.element) is rows[run_id] for run_id in ids)
    assert env.store.switches.listing_threads == []
    selected = [run_id for run_id, row in rows.items() if "selected" in row.classes]
    assert selected == [ids[0]]
    assert {run_id: row.props["aria-selected"] for run_id, row in rows.items()} == {
        run_id: str(run_id == ids[0]).lower() for run_id in ids
    }
    assert has_marker(user, f"title:{ids[0]}")


async def test_the_folder_is_read_once_at_start_and_off_the_event_loop(env: Env) -> None:
    loop_thread = threading.get_ident()
    readers = env.store.switches.listing_threads
    readers.clear()

    await env.user.open("/")
    for _ in range(3):
        await env.page.tick()
    await settle(env)
    assert len(readers) == 1

    reload_folder(env.user)
    await settle(env)
    assert len(readers) == 2
    assert loop_thread not in readers


async def test_an_older_folder_read_does_not_replace_a_newer_one(env: Env) -> None:
    hold = Hold()
    env.store.switches.after_listing = hold.block
    older = asyncio.create_task(env.page.listing.refresh())
    await poll(hold.started.is_set)
    [run_id] = old_runs(env, 1)

    await env.page.listing.refresh()
    hold.release.set()
    await older
    await settle(env)

    assert is_listed(env.user, run_id)


async def test_the_first_look_at_the_recorder_reports_why_a_device_is_lost(env: Env) -> None:
    reason = "Example Mic now runs at 44100 Hz, not the 48000 Hz of its track."
    status = RecorderStatus(
        state=RecorderState.RECORDING,
        run_id="2026-11-26_09-30-00",
        devices=frozenset({MIC.id}),
        lost=frozenset({MIC.id}),
        lost_reasons={MIC.id: reason},
    )
    env.recorder.reported = status
    await env.user.open("/")
    assert env.user.client
    page = env.page

    with env.user.client:
        await page.tick()

    assert env.user.notify.contains(reason)


async def test_a_job_that_already_ran_does_not_rebuild_the_list_on_the_first_look(
    env: Env,
) -> None:
    info = add_run(env, 1, status=done_status())
    await env.user.open("/")
    assert env.user.client
    row = element_of(env.user, f"run:{info.id}", ui.element)

    with env.user.client:
        await env.page.tick()
    await settle(env)

    assert element_of(env.user, f"run:{info.id}", ui.element) is row


async def test_a_folder_that_cannot_be_listed_says_so_in_the_list(env: Env) -> None:
    env.store.switches.runs_error = OSError("folder unreadable")

    reload_folder(env.user)
    await settle(env)

    await sees(env.user, "The recordings could not be listed. Check the folder")


async def test_the_folder_is_shown_with_its_slashes_in_place(env: Env) -> None:
    await _open_settings(env)
    label = env.user.find(marker="save-dir").elements.pop()
    assert isinstance(label, ui.label)

    assert label.text == LTR_MARK + str(env.controller.folder.path) + LTR_MARK


async def test_clicking_the_folder_opens_it_in_the_file_manager(env: Env) -> None:
    await _open_settings(env)
    env.user.find(marker="save-dir").click()
    await settle(env)

    assert env.dialogs.opened == [str(env.controller.folder.path.resolve())]


async def test_a_folder_that_cannot_be_opened_says_why(env: Env) -> None:
    env.dialogs.open_problem = "No file manager is installed."
    await _open_settings(env)
    env.user.find(marker="save-dir").click()
    await settle(env)

    await sees(env.user, "No file manager is installed.")
