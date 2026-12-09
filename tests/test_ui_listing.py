"""Reading the recordings folder: what is read, when, and what is said when it fails."""

import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user import User
from ui_checks import old_runs
from ui_harness import (
    MIC,
    NOW,
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    is_listed,
    page_env,
    poll,
    settle,
)

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.runs import RunInfo
from pyscribe.storage.runs import INFO_FILE
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.run_list import LTR_MARK


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_every_recording_that_is_not_archived_is_listed(env: Env) -> None:
    ids = old_runs(env, 25)
    env.user.find(marker="refresh-runs").click()
    await settle()

    assert _shown_runs(env.user, ids) == ids
    assert not has_marker(env.user, "show-archived")


async def test_an_unreadable_entry_is_listed_with_its_problem(env: Env) -> None:
    user = env.user
    run_id, path = env.store.folders.create(NOW)
    (path / INFO_FILE).write_text("{broken", encoding="utf-8")
    user.find(marker="refresh-runs").click()
    await settle()

    user.find(marker=f"run:{run_id}").click()
    await settle()

    await user.should_see(f"{INFO_FILE} in")
    await user.should_see("cannot be read")
    labels = [e for e in user.find(run_id).elements if type(e) is ui.label and e.text == run_id]
    assert len(labels) == 3  # title and date in the list, the heading line


async def test_a_folder_that_cannot_be_listed_is_explained(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable() -> None:
        msg = "folder unreadable"
        raise OSError(msg)

    monkeypatch.setattr(env.controller.runs, "views", unreadable)

    env.user.find(marker="refresh-runs").click()
    await settle()

    assert env.user.notify.contains("folder unreadable")
    await env.user.should_not_see("Nothing recorded yet")


async def test_selecting_a_recording_reads_the_folder_once(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cost driver: recordings read from disk; the detail pane needs only the selected one."""
    ids = old_runs(env, 20)
    reads: list[str] = []
    load_info = env.store.load_info

    def counted(run_id: str) -> RunInfo:
        reads.append(run_id)
        return load_info(run_id)

    env.user.find(marker="refresh-runs").click()
    await settle()
    monkeypatch.setattr(env.store, "load_info", counted)
    env.user.find(marker=f"run:{ids[-2]}").click()
    await settle()

    assert len(reads) <= len(ids) + 2  # the list once, then only the selected recording


def _shown_runs(user: User, ids: list[str]) -> list[str]:
    return [run_id for run_id in ids if is_listed(user, run_id)]


async def test_selecting_a_recording_does_not_rebuild_or_reread_the_list(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    ids = old_runs(env, 5)
    await user.open("/")
    rows = {run_id: element_of(user, f"run:{run_id}", ui.element) for run_id in ids}
    listed: list[None] = []
    runs = env.controller.runs.views

    def counted() -> list[RunView]:
        listed.append(None)
        return runs()

    monkeypatch.setattr(env.controller.runs, "views", counted)

    user.find(marker=f"run:{ids[0]}").click()
    await settle()

    assert all(element_of(user, f"run:{run_id}", ui.element) is rows[run_id] for run_id in ids)
    assert listed == []
    selected = [run_id for run_id, row in rows.items() if "selected" in row.classes]
    assert selected == [ids[0]]
    assert {run_id: row.props["aria-selected"] for run_id, row in rows.items()} == {
        run_id: str(run_id == ids[0]).lower() for run_id in ids
    }
    assert has_marker(user, f"title:{ids[0]}")


async def test_the_folder_is_read_once_at_start_and_off_the_event_loop(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_thread = threading.get_ident()
    readers: list[int] = []
    runs = env.controller.runs.views

    def counted() -> list[RunView]:
        readers.append(threading.get_ident())
        return runs()

    monkeypatch.setattr(env.controller.runs, "views", counted)

    await env.user.open("/")
    for _ in range(3):  # the page's own ticks have nothing new to show
        await env.page.tick()
    await settle()
    assert len(readers) == 1

    env.user.find(marker="refresh-runs").click()
    await settle()
    assert len(readers) == 2
    assert loop_thread not in readers


async def test_an_older_folder_read_does_not_replace_a_newer_one(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()
    reads: list[None] = []
    runs = env.controller.runs.views

    def gated() -> list[RunView]:
        first = not reads
        reads.append(None)
        listed = runs()  # what the folder holds at the time of the read
        if first:
            started.set()
            assert release.wait(timeout=10)
        return listed

    monkeypatch.setattr(env.controller.runs, "views", gated)
    older = asyncio.create_task(env.page.listing.refresh())
    await poll(started.is_set, deadline_s=10)
    [run_id] = old_runs(env, 1)  # arrives after the first read began

    await env.page.listing.refresh()
    release.set()
    await older
    await settle()

    assert is_listed(env.user, run_id)


async def test_the_first_look_at_the_recorder_reports_why_a_device_is_lost(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = "Example Mic now runs at 44100 Hz, not the 48000 Hz of its track."
    status = RecorderStatus(
        state=RecorderState.RECORDING,
        run_id="2026-11-26_09-30-00",
        devices=frozenset({MIC.id}),
        lost=frozenset({MIC.id}),
        lost_reasons={MIC.id: reason},
    )
    monkeypatch.setattr(env.controller.recording, "status", lambda: status)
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
    await settle()

    assert element_of(env.user, f"run:{info.id}", ui.element) is row


async def test_a_folder_that_cannot_be_listed_says_so_in_the_list(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable() -> None:
        msg = "folder unreadable"
        raise OSError(msg)

    monkeypatch.setattr(env.controller.runs, "views", unreadable)

    env.user.find(marker="refresh-runs").click()
    await settle()

    await env.user.should_see("The recordings could not be listed. Check the folder")


async def test_the_folder_is_shown_with_its_slashes_in_place(env: Env) -> None:
    label = env.user.find(marker="save-dir").elements.pop()
    assert isinstance(label, ui.label)

    assert label.text == LTR_MARK + str(env.controller.folder.path) + LTR_MARK


async def test_the_reload_button_spins_while_the_folder_is_read(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()
    runs = env.controller.runs.views

    def slow_disk() -> list[RunView]:
        started.set()
        assert release.wait(timeout=10)
        return runs()

    def spinning() -> bool:
        return bool(element_of(env.user, "refresh-runs", ui.button).props.get("loading"))

    assert not spinning()
    monkeypatch.setattr(env.controller.runs, "views", slow_disk)
    reading = asyncio.create_task(env.page.listing.refresh())
    await poll(started.is_set, deadline_s=10)
    await env.page.tick()

    assert spinning()
    release.set()
    await reading
    await env.page.tick()
    assert not spinning()
