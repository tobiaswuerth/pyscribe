from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from samples import NOW
from ui_checks import old_runs
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    hides,
    long_transcript,
    page_env,
    reload_folder,
    sees,
    select_run,
    settle,
    start_recording,
    transcribed_recording,
    until,
)

from pyscribe.domain.file_names import INFO_FILE
from pyscribe.ui.view.describe import short_date


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_audio_and_then_the_whole_entry_can_be_deleted(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)

    user.find(marker=f"delete-audio:{run_id}").click()
    await settle(env)
    await sees(user, "cannot be transcribed again")
    user.find(marker="confirm").click()
    await settle(env)

    assert env.store.load_info(run_id).audio_deleted
    await sees(user, "Audio deleted")
    assert not has_marker(user, f"transcript-menu:{run_id}")
    assert element_of(user, f"copy:{run_id}", ui.button).text == "Copy transcript"
    assert not has_marker(user, f"transcribe-again:{run_id}")

    user.find(marker=f"delete:{run_id}").click()
    await settle(env)
    await sees(user, "goes with its audio, transcript and summary")
    user.find(marker="confirm").click()
    await settle(env)

    assert not env.store.folders.run_dir(run_id).exists()
    await hides(user, marker=f"run:{run_id}")


async def test_the_delete_question_names_an_untitled_recording_as_the_list_does(env: Env) -> None:
    run_id = add_run(env, 2, audio=100).id
    await select_run(env, run_id)
    created = env.store.load_info(run_id).created
    shown = short_date(created, year=env.controller.now().year)

    env.user.find(marker=f"delete:{run_id}").click()

    await sees(
        env.user,
        f"\u201c{shown}\u201d goes with its audio, transcript and summary. This cannot be undone.",
    )


async def test_confirming_with_nothing_pending_deletes_nothing(env: Env) -> None:
    [run_id] = old_runs(env, 1)

    await env.page.w.confirm.confirm()
    await settle(env)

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
    await settle(env)
    await sees(user, "goes with its audio, transcript and summary")
    assert not has_marker(user, f"transcribe:{run_id}")
    user.find(marker="confirm").click()
    await settle(env)

    assert not path.exists()
    await hides(user, marker=f"run:{run_id}")


async def test_a_recording_that_cannot_be_stopped_is_reported_and_keeps_running(
    env: Env,
) -> None:
    run_id = await start_recording(env)
    other = add_run(env, 1)
    env.page.selection.select(other.id)

    env.recorder.stop_error = OSError("The disk is gone")
    env.user.find(marker="stop").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains("The disk is gone"))
    assert env.controller.recording.status().run_id == run_id
    assert has_marker(env.user, f"title:{other.id}")
    env.recorder.stop_error = None
    env.user.find(marker="stop").click()
    await settle(env)


async def test_deleting_the_shown_recording_shows_the_next_older_one(env: Env) -> None:
    oldest, middle, _newest = old_runs(env, 3)
    reload_folder(env.user)
    await settle(env)
    env.user.find(marker=f"run:{middle}").click()
    await settle(env)

    env.user.find(marker=f"delete:{middle}").click()
    await settle(env)
    await sees(env.user, "This cannot be undone")
    env.user.find(marker="confirm").click()
    await settle(env)

    await sees(env.user, marker=f"title:{oldest}")
    assert env.page.w.state.selected == oldest


async def test_deleting_the_oldest_shown_recording_shows_the_newer_one(env: Env) -> None:
    oldest, newest = old_runs(env, 2)
    reload_folder(env.user)
    await settle(env)
    env.user.find(marker=f"run:{oldest}").click()
    await settle(env)

    env.user.find(marker=f"delete:{oldest}").click()
    await settle(env)
    await sees(env.user, "This cannot be undone")
    env.user.find(marker="confirm").click()
    await settle(env)

    await sees(env.user, marker=f"title:{newest}")


async def test_the_audio_is_deleted_from_a_plain_red_button_after_a_titled_question(
    env: Env,
) -> None:
    info = add_run(env, 1, audio=10, transcript=long_transcript(), status=done_status())
    await select_run(env, info.id)
    button = element_of(env.user, f"delete-audio:{info.id}", ui.button)

    env.user.find(marker=f"delete-audio:{info.id}").click()
    await settle(env)

    assert (button.text, "ps-remove" in button.classes) == ("Delete", True)
    assert element_of(env.user, "confirm-title", ui.label).text == "Delete the audio?"
    await sees(env.user, "The audio of \u201c1 Nov, 09:30\u201d goes")
