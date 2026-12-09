"""Deleting audio and recordings from the page."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ui_checks import old_runs
from ui_harness import (
    NOW,
    Env,
    add_run,
    done_status,
    echo_play,
    has_marker,
    long_transcript,
    page_env,
    select_run,
    settle,
    start_recording,
    transcribed_recording,
)

from pyscribe.storage.runs import INFO_FILE
from pyscribe.ui.control.views import Saved


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_audio_and_then_the_whole_entry_can_be_deleted(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)

    user.find(marker=f"delete-audio:{run_id}").click()
    await settle()
    await user.should_see("cannot be transcribed again")
    user.find(marker="confirm").click()
    await settle()

    assert env.store.load_info(run_id).audio_deleted
    await user.should_see("audio deleted")
    await user.should_not_see(marker=f"transcribe:{run_id}")

    user.find(marker=f"delete:{run_id}").click()
    await settle()
    await user.should_see("with its audio and transcript")
    user.find(marker="confirm").click()
    await settle()

    assert not env.store.folders.run_dir(run_id).exists()
    await user.should_not_see(marker=f"run:{run_id}")


async def test_confirming_with_nothing_pending_deletes_nothing(env: Env) -> None:
    [run_id] = old_runs(env, 1)

    await env.page.w.confirm.confirm()
    await settle()

    assert env.store.folders.run_dir(run_id).exists()


async def test_delete_audio_is_offered_only_for_a_transcribed_recording_with_audio(
    env: Env,
) -> None:
    user = env.user
    untranscribed = add_run(env, 1, audio=100)
    transcribed = add_run(env, 2, audio=100, transcript=long_transcript(), status=done_status())
    deleted = add_run(
        env, 3, transcript=long_transcript(), status=done_status(), audio_deleted=True
    )

    offered = {}
    for info in (untranscribed, transcribed, deleted):
        await select_run(env, info.id)
        assert has_marker(user, f"delete:{info.id}")
        offered[info.id] = has_marker(user, f"delete-audio:{info.id}")

    assert offered == {untranscribed.id: False, transcribed.id: True, deleted.id: False}


async def test_an_unreadable_recording_can_be_deleted(env: Env) -> None:
    user = env.user
    run_id, path = env.store.folders.create(NOW)
    (path / INFO_FILE).write_text("{broken", encoding="utf-8")
    await select_run(env, run_id)

    user.find(marker=f"delete:{run_id}").click()
    await settle()
    await user.should_see("with its audio and transcript")
    assert not has_marker(user, f"transcribe:{run_id}")  # nothing else can be done with it
    user.find(marker="confirm").click()
    await settle()

    assert not path.exists()
    await user.should_not_see(marker=f"run:{run_id}")


async def test_a_recording_that_cannot_be_stopped_is_reported_and_keeps_running(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await start_recording(env)
    other = add_run(env, 1)
    env.page.selection.select(other.id)

    def disk_gone() -> Saved:
        msg = "The disk is gone"
        raise OSError(msg)

    monkeypatch.setattr(env.controller.recording, "stop", disk_gone)
    env.user.find(marker="stop").click()
    await settle()

    assert env.user.notify.contains("The disk is gone")
    assert env.controller.recording.status().run_id == run_id
    # nothing was saved, so nothing is shown as saved
    assert has_marker(env.user, f"title:{other.id}")
    monkeypatch.undo()
    env.user.find(marker="stop").click()
    await settle()


async def test_deleting_the_shown_recording_shows_the_next_older_one(env: Env) -> None:
    oldest, middle, newest = old_runs(env, 3)
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{middle}").click()
    await settle()

    env.user.find(marker=f"delete:{middle}").click()
    await settle()
    await env.user.should_see("This cannot be undone")
    env.user.find(marker="confirm").click()
    await settle()

    await env.user.should_see(marker=f"title:{oldest}")
    assert env.page.w.state.selected == oldest
    assert newest != oldest


async def test_deleting_the_oldest_shown_recording_shows_the_newer_one(env: Env) -> None:
    oldest, newest = old_runs(env, 2)
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{oldest}").click()
    await settle()

    env.user.find(marker=f"delete:{oldest}").click()
    await settle()
    await env.user.should_see("This cannot be undone")
    env.user.find(marker="confirm").click()
    await settle()

    await env.user.should_see(marker=f"title:{newest}")
