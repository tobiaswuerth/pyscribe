import re
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakes import FakeHub
from nicegui import ui
from ui_bulk_checks import SUMMARY, button, confirm, press, select_all, transcribed
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    hang_play,
    has_marker,
    long_transcript,
    page_env,
    reload_folder,
    sees,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.jobs import JobState
from pyscribe.domain.notes import RunNotes
from pyscribe.ui.control.state import MOVING

README = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_transcribe_queues_the_selected_recordings_that_have_no_transcript(env: Env) -> None:
    new = add_run(env, 1, audio=100).id
    done = transcribed(env, 2)
    no_audio = add_run(env, 3, audio_deleted=True).id
    await select_all(env, [new, done, no_audio])

    assert button(env, "bulk-transcribe").text == "Transcribe (1)"
    await press(env, "bulk-transcribe")

    await until(
        env, lambda: (s := env.jobs.watch.status(new)) is not None and s.state is JobState.DONE
    )
    assert env.user.notify.contains("Queued 1 recording for transcription.")
    assert not env.user.notify.contains("skipped")
    assert env.jobs.watch.status(no_audio) is None


async def test_an_action_on_several_names_once_why_it_skipped_them(tmp_path: Path) -> None:
    async for env in page_env(tmp_path, echo_play, FakeHub(token=None)):
        first, second = add_run(env, 1, audio=100).id, add_run(env, 2, audio=100).id
        await select_all(env, [first, second])

        await press(env, "bulk-transcribe")

        assert env.user.notify.contains(
            "2 recordings skipped: Separating speakers needs a free Hugging Face token."
        )
        assert env.jobs.watch.status(first) is None


async def test_summarize_writes_the_summaries_one_after_another(env: Env) -> None:
    first, second = transcribed(env, 1), transcribed(env, 2)
    summarized = add_run(env, 3, transcript=long_transcript(), notes=RunNotes(summary=SUMMARY)).id
    await select_all(env, [first, second, summarized])

    assert button(env, "bulk-summarize").text == "Summarize (2)"
    await press(env, "bulk-summarize")

    await until(env, lambda: env.user.notify.contains("Summarized 2 recordings."))
    assert len(env.summarizer.calls) == 2
    assert env.store.load_notes(first).summary is not None
    assert env.store.load_notes(second).summary is not None


async def test_the_first_summary_that_fails_stops_the_rest(env: Env) -> None:
    first, second = transcribed(env, 1), transcribed(env, 2)
    await select_all(env, [first, second])
    env.summarizer.error = "Not logged in · Please run /login"

    await press(env, "bulk-summarize")

    await until(env, lambda: env.user.notify.contains("Summarized 0 of 2: Not logged in"))
    assert len(env.summarizer.calls) == 1


async def test_summarizing_several_goes_past_one_deleted_meanwhile(env: Env) -> None:
    first, deleted, last = (transcribed(env, day) for day in (3, 2, 1))
    await select_all(env, [first, deleted, last])
    env.summarizer.hold = threading.Event()
    await press(env, "bulk-summarize")
    await until(env, env.summarizer.started.is_set)

    env.controller.actions.delete_run(deleted)
    env.summarizer.hold.set()

    await until(env, lambda: env.user.notify.contains("Summarized 2 recordings. 1 recording"))
    assert env.user.notify.contains("1 recording skipped: It was deleted already.")
    assert env.store.load_notes(last).summary is not None


async def test_summarizing_several_keeps_a_summary_written_meanwhile(env: Env) -> None:
    first, written, last = (transcribed(env, day) for day in (3, 2, 1))
    await select_all(env, [first, written, last])
    env.summarizer.hold = threading.Event()
    await press(env, "bulk-summarize")
    await until(env, env.summarizer.started.is_set)

    env.store.save_notes(written, RunNotes(summary=SUMMARY))
    env.summarizer.hold.set()

    await until(env, lambda: env.user.notify.contains("Summarized 2 recordings."))
    assert len(env.summarizer.calls) == 2
    assert env.store.load_notes(written).summary == SUMMARY
    assert env.store.load_notes(last).summary is not None


async def test_archive_and_unarchive_several(env: Env) -> None:
    first, second = add_run(env, 1).id, add_run(env, 2).id
    await select_all(env, [first, second])

    await press(env, "bulk-archive")

    assert env.store.load_notes(first).archived
    assert env.store.load_notes(second).archived
    assert env.user.notify.contains("Archived 2 recordings.")
    await press(env, "show-archived")
    await select_all(env, [first, second])
    assert button(env, "bulk-unarchive").text == "Unarchive (2)"
    await press(env, "bulk-unarchive")
    assert not env.store.load_notes(first).archived
    assert env.user.notify.contains("Took 2 recordings out of the archive.")


async def test_the_readme_names_every_action_on_several(env: Env) -> None:
    active, archived = add_run(env, 1).id, add_run(env, 2, notes=RunNotes(archived=True)).id
    reload_folder(env.user)
    await settle(env)
    await press(env, "show-archived")
    await select_all(env, [active, archived])

    bulk = element_of(env.user, "bulk", ui.column)
    counted = [b.text for b in bulk.descendants() if isinstance(b, ui.button) and "(" in b.text]
    actions = [text.rsplit(" (", 1)[0] for text in counted]
    offered = re.search(r"pane then offers\s(.*?)\sfor all of them", README, re.DOTALL)

    assert len(actions) == 7
    assert offered, "the README says what 'the middle pane then offers ... for all of them'"
    assert [action for action in actions if f"**{action}**" not in offered[1]] == []


async def test_deleting_the_audio_of_several_asks_first(env: Env) -> None:
    first, second = transcribed(env, 1), transcribed(env, 2)
    untranscribed = add_run(env, 3, audio=100).id
    await select_all(env, [first, second, untranscribed])
    assert button(env, "bulk-delete-audio").text == "Delete audio (2)"

    await press(env, "bulk-delete-audio")
    await sees(env.user, "Delete the audio of 2 recordings?")
    await confirm(env)

    assert env.store.load_info(first).audio_deleted
    assert env.store.load_info(second).audio_deleted
    assert not env.store.load_info(untranscribed).audio_deleted
    assert env.user.notify.contains("Deleted the audio of 2 recordings.")


async def test_deleting_several_asks_first(env: Env) -> None:
    first, second, kept = add_run(env, 1).id, add_run(env, 2).id, add_run(env, 3).id
    await select_all(env, [first, second])

    slots = [
        element_of(env.user, m, ui.button).parent_slot for m in ("bulk-delete", "bulk-delete-audio")
    ]
    together = {id(slot.parent) for slot in slots if slot is not None}
    await press(env, "bulk-delete")
    await sees(env.user, "Delete 2 recordings?")
    await confirm(env)

    assert (len(slots), len(together)) == (2, 1)

    assert not env.store.folders.run_dir(first).exists()
    assert not env.store.folders.run_dir(second).exists()
    assert env.user.notify.contains("Deleted 2 recordings.")
    assert has_marker(env.user, f"title:{kept}")


async def test_an_action_refused_for_all_of_them_says_why(env: Env) -> None:
    first, second = add_run(env, 1).id, add_run(env, 2).id
    await select_all(env, [first, second])

    with env.controller.guard.moving():
        await press(env, "bulk-archive")

    await until(env, lambda: env.user.notify.contains(MOVING))
    assert not env.store.load_notes(first).archived


async def test_the_recording_under_way_is_left_out_of_actions_on_several(env: Env) -> None:
    recording = await start_recording(env)
    other = add_run(env, 1, audio=100).id
    await select_all(env, [recording, other])

    assert [button(env, f"bulk-{key}").text for key in ("transcribe", "archive", "delete")] == [
        "Transcribe (1)",
        "Archive (1)",
        "Delete (1)",
    ]
    await press(env, "stop")


@pytest.fixture
async def hanging_env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, hang_play):
        yield e


async def test_a_recording_being_transcribed_is_left_out_of_actions_on_several(
    hanging_env: Env,
) -> None:
    env = hanging_env
    running = add_run(env, 1, audio=100).id
    other = add_run(env, 2, audio=100).id
    env.controller.actions.transcribe(running)
    await until(
        hanging_env,
        lambda: (s := env.jobs.watch.status(running)) is not None and s.state is JobState.RUNNING,
    )
    await select_all(env, [running, other])

    assert [button(env, f"bulk-{key}").text for key in ("transcribe", "delete")] == [
        "Transcribe (1)",
        "Delete (1)",
    ]
    env.controller.actions.abort(running)
    await until(
        hanging_env,
        lambda: (s := env.jobs.watch.status(running)) is not None and s.state is JobState.CANCELLED,
    )


async def test_summarizing_several_goes_past_one_transcribed_again_meanwhile(
    hanging_env: Env,
) -> None:
    env = hanging_env
    first, again, last = (transcribed(env, day) for day in (3, 2, 1))
    await select_all(env, [first, again, last])
    env.summarizer.hold = threading.Event()
    await press(env, "bulk-summarize")
    await until(env, env.summarizer.started.is_set)

    env.controller.actions.transcribe(again)
    env.summarizer.hold.set()

    await until(env, lambda: env.user.notify.contains("Summarized 2 recordings. 1 recording"))
    assert env.user.notify.contains("1 recording skipped: Wait for the transcription to finish")
    assert env.store.load_notes(last).summary is not None
    env.controller.actions.abort(again)


async def test_summarizing_several_leaves_out_one_being_transcribed_again(
    hanging_env: Env,
) -> None:
    env = hanging_env
    first, again, last = (transcribed(env, day) for day in (1, 2, 3))
    env.controller.actions.transcribe(again)
    await until(
        hanging_env,
        lambda: (s := env.jobs.watch.status(again)) is not None and s.state is JobState.RUNNING,
    )
    await select_all(env, [first, again, last])
    assert button(env, "bulk-summarize").text == "Summarize (2)"

    await press(env, "bulk-summarize")

    await until(hanging_env, lambda: env.store.load_notes(first).summary is not None)
    await until(hanging_env, lambda: env.store.load_notes(last).summary is not None)
    assert env.store.load_notes(again).summary is None
    env.controller.actions.abort(again)
