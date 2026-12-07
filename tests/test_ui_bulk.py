"""Actions on several selected recordings, and notes saved as files (for an Obsidian vault)."""

import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakes import FakeHub
from nicegui import ui
from ui_harness import (
    NOW,
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    hang_play,
    has_marker,
    long_transcript,
    page_env,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState
from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.ui.controller import MOVING, Outcome

CTRL = {"ctrlKey": True}
README = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
SUMMARY = Summary(markdown="## Summary\n\nKurz.", model="haiku", created=NOW)


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def _select_all(env: Env, run_ids: list[str]) -> None:
    """List the recordings again and select them all: one with a click, the rest with Ctrl."""
    env.user.find(marker="refresh-runs").click()
    await settle()
    first, *rest = run_ids
    env.user.find(marker=f"run:{first}").click()
    for run_id in rest:
        env.user.find(marker=f"run:{run_id}").trigger("click", CTRL)
    await settle()


def _button(env: Env, marker: str) -> ui.button:
    return element_of(env.user, marker, ui.button)


async def _press(env: Env, marker: str) -> None:
    env.user.find(marker=marker).click()
    await settle()


def _notes_in(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.md"))


async def _confirm(env: Env) -> None:
    await _press(env, "confirm")


def _transcribed(env: Env, day: int, **notes: str) -> str:
    return add_run(
        env,
        day,
        audio=100,
        transcript=long_transcript(),
        status=done_status(),
        notes=RunNotes(title=notes.get("title")),
    ).id


# Transcribe, summarize, archive -----------------------------------------------------------------


async def test_transcribe_queues_the_selected_recordings_that_have_no_transcript(env: Env) -> None:
    new = add_run(env, 1, audio=100).id
    done = _transcribed(env, 2)
    no_audio = add_run(env, 3, audio_deleted=True).id
    await _select_all(env, [new, done, no_audio])

    assert _button(env, "bulk-transcribe").text == "Transcribe (1)"
    await _press(env, "bulk-transcribe")

    await until(lambda: (s := env.jobs.status(new)) is not None and s.state is JobState.DONE)
    assert env.user.notify.contains("Queued 1 recording for transcription.")
    assert not env.user.notify.contains("skipped")  # those it does not suit are not even tried
    assert env.jobs.status(no_audio) is None


async def test_an_action_on_several_names_once_why_it_skipped_them(tmp_path: Path) -> None:
    async for env in page_env(tmp_path, echo_play, FakeHub(token=None)):
        first, second = add_run(env, 1, audio=100).id, add_run(env, 2, audio=100).id
        await _select_all(env, [first, second])

        await _press(env, "bulk-transcribe")

        assert env.user.notify.contains(
            "2 recordings skipped: Separating speakers needs a free Hugging Face token."
        )
        assert env.jobs.status(first) is None


async def test_summarize_writes_the_summaries_one_after_another(env: Env) -> None:
    first, second = _transcribed(env, 1), _transcribed(env, 2)
    summarized = add_run(env, 3, transcript=long_transcript(), notes=RunNotes(summary=SUMMARY)).id
    await _select_all(env, [first, second, summarized])

    assert _button(env, "bulk-summarize").text == "Summarize (2)"
    await _press(env, "bulk-summarize")

    await until(lambda: env.user.notify.contains("Summarized 2 recordings."))
    assert len(env.summarizer.calls) == 2
    assert env.store.load_notes(first).summary is not None
    assert env.store.load_notes(second).summary is not None


async def test_the_first_summary_that_fails_stops_the_rest(env: Env) -> None:
    first, second = _transcribed(env, 1), _transcribed(env, 2)
    await _select_all(env, [first, second])
    env.summarizer.error = "Not logged in · Please run /login"

    await _press(env, "bulk-summarize")

    await until(lambda: env.user.notify.contains("Summarized 0 of 2: Not logged in"))
    assert len(env.summarizer.calls) == 1


async def test_archive_and_unarchive_several(env: Env) -> None:
    first, second = add_run(env, 1).id, add_run(env, 2).id
    await _select_all(env, [first, second])

    await _press(env, "bulk-archive")

    assert env.store.load_notes(first).archived
    assert env.store.load_notes(second).archived
    assert env.user.notify.contains("Archived 2 recordings.")
    await _press(env, "show-archived")
    await _select_all(env, [first, second])
    assert _button(env, "bulk-unarchive").text == "Unarchive (2)"
    await _press(env, "bulk-unarchive")
    assert not env.store.load_notes(first).archived
    assert env.user.notify.contains("Took 2 recordings out of the archive.")


async def test_the_readme_names_every_action_on_several(env: Env) -> None:
    active, archived = add_run(env, 1).id, add_run(env, 2, notes=RunNotes(archived=True)).id
    env.user.find(marker="refresh-runs").click()
    await settle()
    await _press(env, "show-archived")
    await _select_all(env, [active, archived])

    bulk = element_of(env.user, "bulk", ui.column)
    counted = [b.text for b in bulk.descendants() if isinstance(b, ui.button) and "(" in b.text]
    actions = [text.rsplit(" (", 1)[0] for text in counted]
    offered = re.search(r"pane then offers\s(.*?)\sfor all of them", README, re.DOTALL)

    assert len(actions) == 7
    assert offered, "the README says what 'the middle pane then offers ... for all of them'"
    assert [action for action in actions if f"**{action}**" not in offered[1]] == []


# Delete -----------------------------------------------------------------------------------------


async def test_deleting_the_audio_of_several_asks_first(env: Env) -> None:
    first, second = _transcribed(env, 1), _transcribed(env, 2)
    untranscribed = add_run(env, 3, audio=100).id
    await _select_all(env, [first, second, untranscribed])
    assert _button(env, "bulk-delete-audio").text == "Delete audio (2)"

    await _press(env, "bulk-delete-audio")
    await env.user.should_see("Delete the audio files of 2 recordings?")
    await _confirm(env)

    assert env.store.load_info(first).audio_deleted
    assert env.store.load_info(second).audio_deleted
    assert not env.store.load_info(untranscribed).audio_deleted
    assert env.user.notify.contains("Deleted the audio of 2 recordings.")


async def test_deleting_several_asks_first(env: Env) -> None:
    first, second, kept = add_run(env, 1).id, add_run(env, 2).id, add_run(env, 3).id
    await _select_all(env, [first, second])

    await _press(env, "bulk-delete")
    await env.user.should_see("Delete 2 recordings with their audio and transcripts?")
    await _confirm(env)

    assert not env.store.run_dir(first).exists()
    assert not env.store.run_dir(second).exists()
    assert env.user.notify.contains("Deleted 2 recordings.")
    assert has_marker(env.user, f"title:{kept}")


# Notes as files ---------------------------------------------------------------------------------


async def test_the_first_note_saved_asks_for_the_notes_folder(env: Env, tmp_path: Path) -> None:
    vault = tmp_path / "Vault"
    vault.mkdir()
    env.dialogs.folder = vault
    run_id = _transcribed(env, 2, title="Weekly sync: plan?")
    await _select_all(env, [run_id])

    await _press(env, f"save-md:{run_id}")

    assert env.dialogs.picked_for == ["Folder for notes"]
    note = vault / "20261102 - Weekly sync plan.md"
    assert note.read_text(encoding="utf-8").startswith('---\ntitle: "Weekly sync: plan?"')
    assert env.settings_store.load().notes_dir == vault
    assert env.user.notify.contains(f"Saved {note.name} in {vault}.")


async def test_a_recordings_note_saved_before_is_replaced_only_when_confirmed(
    env: Env, tmp_path: Path
) -> None:
    env.controller.set_notes_dir(tmp_path)
    run_id = _transcribed(env, 2, title="Plan")
    note = env.controller.save_note(run_id)
    added = note.read_text(encoding="utf-8") + "\nWhat I added in Obsidian\n"
    note.write_text(added, encoding="utf-8")
    await _select_all(env, [run_id])

    await _press(env, f"save-md:{run_id}")
    await env.user.should_see("Replace it with this recording's note?")
    assert note.read_text(encoding="utf-8") == added
    await _confirm(env)

    assert "What I added" not in note.read_text(encoding="utf-8")
    assert env.user.notify.contains(f"Saved {note.name}")


async def test_a_note_of_ones_own_with_that_name_is_kept_and_the_new_one_numbered(
    env: Env, tmp_path: Path
) -> None:
    env.controller.set_notes_dir(tmp_path)
    run_id = _transcribed(env, 2, title="Plan")
    own = tmp_path / "20261102 - Plan.md"
    own.write_text("What I wrote myself", encoding="utf-8")
    await _select_all(env, [run_id])

    await _press(env, f"save-md:{run_id}")

    assert own.read_text(encoding="utf-8") == "What I wrote myself"
    assert env.user.notify.contains("Saved 20261102 - Plan (2).md")


async def test_no_note_is_saved_when_no_folder_is_chosen(env: Env, tmp_path: Path) -> None:
    run_id = _transcribed(env, 2)
    await _select_all(env, [run_id])

    await _press(env, f"save-md:{run_id}")

    assert env.dialogs.picked_for == ["Folder for notes"]
    assert env.controller.notes_dir is None
    assert _notes_in(tmp_path) == []


async def test_a_note_that_cannot_be_written_says_why(env: Env, tmp_path: Path) -> None:
    vault = tmp_path / "Vault"
    vault.mkdir()
    env.controller.set_notes_dir(vault)
    vault.rmdir()  # the vault was on a drive that is gone now
    run_id = _transcribed(env, 2)
    await _select_all(env, [run_id])

    await _press(env, f"save-md:{run_id}")

    assert not vault.exists()
    assert env.user.notify.contains(str(vault))


async def test_another_notes_folder_can_be_chosen_from_the_menu_and_the_settings(
    env: Env, tmp_path: Path
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    env.controller.set_notes_dir(first)
    run_id = _transcribed(env, 2)
    await _select_all(env, [run_id])
    await env.user.should_see("Save as a file in first")

    env.dialogs.folder = second
    await _press(env, f"notes-dir:{run_id}")
    assert env.controller.notes_dir == second
    env.dialogs.folder = first
    await _press(env, "settings")
    await _press(env, "notes-dir")

    assert env.controller.notes_dir == first
    assert element_of(env.user, "notes-dir-shown", ui.label).text == str(first)


async def test_a_notes_folder_that_does_not_exist_is_refused(env: Env, tmp_path: Path) -> None:
    env.dialogs.folder = tmp_path / "missing"
    await _press(env, "settings")

    await _press(env, "notes-dir")

    assert env.controller.notes_dir is None
    assert env.user.notify.contains("is not an existing folder")


async def test_the_notes_of_several_are_saved_and_one_there_already_is_kept(
    env: Env, tmp_path: Path
) -> None:
    env.controller.set_notes_dir(tmp_path)
    first, second = _transcribed(env, 1, title="Kick-off"), _transcribed(env, 2, title="Review")
    recorded = add_run(env, 3).id
    summary_only = add_run(env, 4, notes=RunNotes(title="Notes only", summary=SUMMARY)).id
    (tmp_path / "20261101 - Kick-off.md").write_text("Mine", encoding="utf-8")
    saved_before = env.controller.save_note(second).read_text(encoding="utf-8") + "\nAdded\n"
    (tmp_path / "20261102 - Review.md").write_text(saved_before, encoding="utf-8")
    await _select_all(env, [first, second, recorded, summary_only])
    assert _button(env, "bulk-save-notes").text == "Save notes (3)"

    await _press(env, "bulk-save-notes")

    assert (tmp_path / "20261101 - Kick-off.md").read_text(encoding="utf-8") == "Mine"
    assert (tmp_path / "20261101 - Kick-off (2).md").exists()
    assert (tmp_path / "20261104 - Notes only.md").exists()
    assert (tmp_path / "20261102 - Review.md").read_text(encoding="utf-8") == saved_before
    assert env.user.notify.contains("Saved the notes of 2 recordings in")
    assert env.user.notify.contains("1 recording skipped: 20261102 - Review.md is in")


async def test_saving_the_notes_of_several_asks_for_the_folder_first(
    env: Env, tmp_path: Path
) -> None:
    first, second = _transcribed(env, 1), _transcribed(env, 2)
    await _select_all(env, [first, second])

    await _press(env, "bulk-save-notes")

    assert env.dialogs.picked_for == ["Folder for notes"]
    assert _notes_in(tmp_path) == []


async def test_an_action_refused_for_all_of_them_says_why(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = add_run(env, 1).id, add_run(env, 2).id
    await _select_all(env, [first, second])

    def moving(run_ids: object, *, archived: bool) -> Outcome:
        del run_ids, archived
        raise InvalidTransitionError(MOVING)

    monkeypatch.setattr(env.controller, "set_archived", moving)
    await _press(env, "bulk-archive")

    assert env.user.notify.contains(MOVING)
    assert not env.store.load_notes(first).archived


async def test_the_recording_under_way_is_left_out_of_actions_on_several(env: Env) -> None:
    recording = await start_recording(env)
    other = add_run(env, 1, audio=100).id
    await _select_all(env, [recording, other])

    assert [_button(env, f"bulk-{key}").text for key in ("transcribe", "archive", "delete")] == [
        "Transcribe (1)",
        "Archive (1)",
        "Delete (1)",
    ]
    await _press(env, "stop")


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
    env.controller.transcribe(running)
    await until(lambda: (s := env.jobs.status(running)) is not None and s.state is JobState.RUNNING)
    await _select_all(env, [running, other])

    assert [_button(env, f"bulk-{key}").text for key in ("transcribe", "delete")] == [
        "Transcribe (1)",
        "Delete (1)",
    ]
    env.controller.abort(running)
    await until(
        lambda: (s := env.jobs.status(running)) is not None and s.state is JobState.CANCELLED
    )
