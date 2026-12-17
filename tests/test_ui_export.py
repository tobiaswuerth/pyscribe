from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fake_services import Hold
from hang_guards import poll
from nicegui import ui
from samples import NOW
from ui_bulk_checks import confirm, press, transcribed
from ui_checks import record_dismissal
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    hang_play,
    has_marker,
    labels_in,
    long_transcript,
    page_env,
    sees,
    select_run,
    until,
)

from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.domain.transcript import Transcript


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


def _text_notes(folder: Path) -> list[Path]:
    return list(folder.rglob("* - Plan.txt"))


async def _shown(env: Env, title: str = "Plan") -> str:
    run_id = transcribed(env, 2, title=title)
    await select_run(env, run_id)
    return run_id


async def test_a_note_is_copied_as_plain_text(env: Env) -> None:
    run_id = await _shown(env)

    await press(env, f"export:{run_id}")
    await press(env, f"copy-text:{run_id}")

    [text] = env.clipboard.texts
    assert text == env.controller.notes.text(run_id)
    assert text.startswith("Plan\n")
    assert env.user.notify.contains("Note copied to the clipboard.")


async def test_a_note_that_cannot_be_built_is_not_copied_as_text(env: Env) -> None:
    run_id = await _shown(env)
    (env.store.folders.run_dir(run_id) / "transcript.json").unlink()

    await press(env, f"export:{run_id}")
    await press(env, f"copy-text:{run_id}")

    assert env.clipboard.texts == []
    assert env.user.notify.contains("There is nothing to note yet: transcribe it first.")


async def test_a_note_is_saved_as_text_where_asked_and_says_so(env: Env, tmp_path: Path) -> None:
    run_id = await _shown(env)
    env.dialogs.folder = tmp_path / "Texts"
    env.dialogs.folder.mkdir()

    await press(env, f"export:{run_id}")
    await press(env, f"save-text:{run_id}")

    assert env.dialogs.picked_for == ["Folder for the note"]
    assert (
        (tmp_path / "Texts" / "20261102 - Plan.txt")
        .read_text(encoding="utf-8")
        .startswith("Plan\n")
    )
    assert env.controller.notes.folders == ()
    assert labels_in(env.user, "step:export")[:2] == ["Exported", "Saved in Texts"]


async def test_a_text_note_keeps_a_file_of_its_name_and_replaces_only_its_own(
    env: Env, tmp_path: Path
) -> None:
    run_id = await _shown(env)
    env.dialogs.folder = tmp_path
    (tmp_path / "20261102 - Plan.txt").write_text("my own lines", encoding="utf-8")

    await press(env, f"export:{run_id}")
    await press(env, f"save-text:{run_id}")
    assert (tmp_path / "20261102 - Plan.txt").read_text(encoding="utf-8") == "my own lines"
    saved = tmp_path / "20261102 - Plan (2).txt"
    assert saved.read_text(encoding="utf-8").startswith("Plan\n")

    saved.write_text("Plan\nmy own lines", encoding="utf-8")
    await press(env, f"export:{run_id}")
    await press(env, f"save-text:{run_id}")
    assert saved.read_text(encoding="utf-8") == "Plan\nmy own lines"
    await confirm(env)
    assert saved.read_text(encoding="utf-8") == env.controller.notes.text(run_id)


async def test_no_text_note_is_saved_when_no_folder_is_chosen(env: Env, tmp_path: Path) -> None:
    run_id = await _shown(env)

    await press(env, f"export:{run_id}")
    await press(env, f"save-text:{run_id}")

    assert env.dialogs.picked_for == ["Folder for the note"]
    assert env.controller.runs.notes(run_id).exported is None
    assert _text_notes(tmp_path) == []


async def test_the_more_menu_shows_the_recording_in_its_folder(env: Env) -> None:
    run_id = await _shown(env)

    await press(env, f"more:{run_id}")
    await press(env, f"show-folder:{run_id}")

    assert env.dialogs.opened == [str(env.controller.runs.run_dir(run_id))]


async def test_the_transcript_tab_stays_chosen_for_the_next_summary(env: Env) -> None:
    summary = Summary(markdown="## Plan\n\nGo.", model="haiku", created=NOW)
    first, second = (
        add_run(
            env,
            day,
            transcript=long_transcript(),
            status=done_status(),
            notes=RunNotes(summary=summary),
        ).id
        for day in (1, 2)
    )
    await select_run(env, first)
    assert has_marker(env.user, f"summary:{first}")

    await press(env, "tab-transcript")
    assert has_marker(env.user, f"text:{first}")
    assert not has_marker(env.user, f"summary:{first}")
    await select_run(env, second)
    assert has_marker(env.user, f"text:{second}")

    await press(env, "tab-summary")
    assert has_marker(env.user, f"summary:{second}")


async def test_a_summary_written_for_the_recording_shown_opens_its_tab(env: Env) -> None:
    summary = Summary(markdown="## Plan\n\nGo.", model="haiku", created=NOW)
    summarized = add_run(
        env, 1, transcript=long_transcript(), status=done_status(), notes=RunNotes(summary=summary)
    ).id
    other = add_run(env, 2, transcript=long_transcript(), status=done_status()).id
    await select_run(env, summarized)
    await press(env, "tab-transcript")
    await select_run(env, other)

    await press(env, f"summarize:{other}")

    await until(env, lambda: has_marker(env.user, f"summary:{other}"))


async def test_an_empty_transcript_says_so(env: Env) -> None:
    empty = Transcript(utterances=(), model="german-turbo", language="de")
    run_id = add_run(env, 1, transcript=empty, status=done_status()).id

    await select_run(env, run_id)

    await sees(env.user, "The transcript is empty: no speech was recognized.")


@pytest.fixture
async def held(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, hang_play):
        yield e


async def test_the_list_shows_a_queued_job_and_joins_the_steps_done(held: Env) -> None:
    running, queued = (add_run(held, day, audio=10).id for day in (1, 2))
    saved = add_run(held, 3, transcript=long_transcript(), status=done_status()).id
    held.controller.actions.transcribe(running)
    held.controller.actions.transcribe(queued)
    await select_run(held, saved)

    assert element_of(held.user, f"status:{queued}", ui.label).text == "Queued"
    dots = element_of(held.user, f"run:{saved}", ui.element).descendants()
    joins = [e.classes for e in dots if e.tag == "b"]
    assert joins == [["done"], [], [], []]


def _with_sound(env: Env, run_id: str) -> None:
    info = env.store.load_info(run_id)
    track = env.store.folders.run_dir(run_id) / info.tracks[0].file
    sf.write(track, np.full(16_000, 0.2, dtype=np.float32), 16_000, format="WAV")
    env.store.save_info(info.model_copy(update={"duration_s": 1.0}))


async def test_the_audio_is_saved_where_asked_and_says_so(env: Env, tmp_path: Path) -> None:
    run_id = await _shown(env)
    _with_sound(env, run_id)
    env.dialogs.folder = tmp_path / "Audio"
    env.dialogs.folder.mkdir()

    await press(env, f"export:{run_id}")
    await press(env, f"save-audio:{run_id}")

    assert env.dialogs.picked_for == ["Folder for the audio"]
    saved = tmp_path / "Audio" / "20261102 - Plan.mp3"
    await until(env, saved.exists)
    assert env.user.notify.contains(f"Saved {saved.name} in {saved.parent}.")


async def test_audio_that_cannot_be_read_is_not_saved_and_says_why(
    env: Env, tmp_path: Path
) -> None:
    run_id = await _shown(env)
    env.dialogs.folder = tmp_path / "Audio"
    env.dialogs.folder.mkdir()

    await press(env, f"export:{run_id}")
    await press(env, f"save-audio:{run_id}")

    await until(env, lambda: env.user.notify.contains("Cannot decode"))
    assert list(env.dialogs.folder.iterdir()) == []


async def test_no_folder_chosen_saves_no_audio(env: Env) -> None:
    run_id = await _shown(env)
    env.dialogs.folder = None

    await press(env, f"export:{run_id}")
    await press(env, f"save-audio:{run_id}")

    assert env.dialogs.picked_for == ["Folder for the audio"]


async def test_a_recording_without_audio_offers_no_audio_to_save(env: Env) -> None:
    run_id = await _shown(env)
    info = env.store.load_info(run_id)
    env.store.save_info(info.model_copy(update={"audio_deleted": True}))
    for track in info.tracks:
        (env.store.folders.run_dir(run_id) / track.file).unlink(missing_ok=True)
    await select_run(env, run_id)

    await press(env, f"export:{run_id}")

    assert has_marker(env.user, f"save-text:{run_id}")
    assert not has_marker(env.user, f"save-audio:{run_id}")


async def test_saving_the_audio_shows_that_it_is_at_work_until_it_is_saved(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await _shown(env)
    _with_sound(env, run_id)
    env.dialogs.folder = tmp_path / "Audio"
    env.dialogs.folder.mkdir()
    await press(env, f"export:{run_id}")
    slow = Hold()
    env.store.switches.before_reading_audio = slow.block
    dismissed: list[ui.element] = []
    monkeypatch.setattr(ui.notification, "dismiss", record_dismissal(dismissed))

    env.user.find(marker=f"save-audio:{run_id}").click()
    await poll(slow.started.is_set)

    [progress] = env.user.find(marker="saving-audio").elements
    assert isinstance(progress, ui.notification)
    assert (progress.message, progress.spinner) == ("Saving the audio\u2026", True)
    assert dismissed == []
    slow.release.set()
    await until(env, lambda: dismissed == [progress])
    assert env.user.notify.contains("Saved 20261102 - Plan.mp3")


async def test_a_save_of_the_audio_that_breaks_takes_its_progress_notice_away(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await _shown(env)
    _with_sound(env, run_id)
    env.dialogs.folder = tmp_path / "Audio"
    env.dialogs.folder.mkdir()
    await press(env, f"export:{run_id}")
    broken: list[bool] = []

    def breaks() -> None:
        broken.append(True)
        msg = "a fault no message was written for"
        raise RuntimeError(msg)

    env.store.switches.before_reading_audio = breaks
    dismissed: list[ui.element] = []
    monkeypatch.setattr(ui.notification, "dismiss", record_dismissal(dismissed))

    env.user.find(marker=f"save-audio:{run_id}").click()
    await until(env, lambda: bool(dismissed))

    assert broken == [True]
    [progress] = dismissed
    assert isinstance(progress, ui.notification)
    assert progress.message == "Saving the audio\u2026"
