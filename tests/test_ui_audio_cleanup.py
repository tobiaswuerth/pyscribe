from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path

import pytest
from nicegui import ui
from samples import MIC, NOW
from ui_bulk_checks import press
from ui_checks import open_settings
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    hang_play,
    long_transcript,
    page_env,
    sees,
    select_run,
    settle,
    shows,
    start_recording,
    until,
)

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import RunNotes, Summary

OLD = (NOW - timedelta(days=16)).day
RECENT = (NOW - timedelta(days=1)).day
SUMMARY = Summary(markdown="## Summary\n\nDone.", model="haiku", created=NOW)


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


@pytest.fixture
async def hanging(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, hang_play):
        yield e


def _transcribed(env: Env, day: int, notes: RunNotes | None = None) -> str:
    if notes is None:
        return add_run(env, day, audio=100, transcript=long_transcript()).id
    return add_run(env, day, audio=100, transcript=long_transcript(), notes=notes).id


def _has_audio(env: Env, run_id: str) -> bool:
    return not env.store.load_info(run_id).audio_deleted


async def _choose(env: Env, rule: str) -> None:
    await open_settings(env)
    element_of(env.user, "delete-audio-after", ui.select).set_value(rule)
    await settle(env)


async def test_a_rule_that_deletes_audio_now_asks_first_and_counts_only_those(
    hanging: Env,
) -> None:
    env = hanging
    old = _transcribed(env, OLD)
    failed_again = add_run(
        env,
        OLD,
        audio=100,
        transcript=long_transcript(),
        status=JobStatus(state=JobState.FAILED, error="Grafikkarte überhitzt"),
    ).id
    busy = _transcribed(env, OLD)
    env.controller.actions.transcribe(busy)
    await until(
        hanging,
        lambda: (s := env.jobs.watch.status(busy)) is not None and s.state is JobState.RUNNING,
    )
    add_run(env, OLD, audio=100)
    add_run(env, OLD, transcript=long_transcript(), audio_deleted=True)
    _transcribed(env, RECENT)

    await _choose(env, "7d")

    await sees(
        env.user, "This deletes the audio of 1 recording now. Their transcripts and notes stay."
    )
    env.user.find("Cancel").click()
    await settle(hanging)
    assert env.controller.cleanup.rule == "never"
    assert element_of(env.user, "delete-audio-after", ui.select).value == "never"
    assert _has_audio(env, old)
    assert _has_audio(env, busy)
    assert _has_audio(env, failed_again)


async def test_a_confirmed_rule_deletes_the_audio_of_old_transcribed_recordings(env: Env) -> None:
    old = _transcribed(env, OLD)
    untranscribed = add_run(env, OLD, audio=100).id
    recent = _transcribed(env, RECENT)

    await _choose(env, "7d")
    env.user.find(marker="confirm").click()

    await until(env, lambda: env.user.notify.contains("Deleted the audio of 1 recording."))
    assert not _has_audio(env, old)
    assert not (env.controller.runs.run_dir(old) / "track0.wav").exists()
    assert env.store.load_transcript(old) is not None
    assert _has_audio(env, untranscribed)
    assert _has_audio(env, recent)
    assert env.settings_store.load().delete_audio_after == "7d"
    assert element_of(env.user, "delete-audio-after", ui.select).value == "7d"


async def test_a_rule_confirmed_once_nothing_was_due_any_more_says_so(env: Env) -> None:
    old = _transcribed(env, OLD)
    await _choose(env, "7d")
    env.controller.actions.delete_audio(old)

    env.user.find(marker="confirm").click()

    await until(env, lambda: env.user.notify.contains("No audio was due for deletion any more."))
    assert not env.user.notify.contains("Deleted the audio of 0 recordings.")
    assert env.settings_store.load().delete_audio_after == "7d"


async def test_a_rule_that_deletes_nothing_now_is_kept_without_asking(env: Env) -> None:
    recent = _transcribed(env, RECENT)

    await _choose(env, "7d")

    await until(env, lambda: env.controller.cleanup.rule == "7d")
    assert not shows(env.user, "This deletes the audio")
    assert _has_audio(env, recent)


async def test_after_the_transcription_the_audio_goes_once_a_transcript_is_saved(
    env: Env,
) -> None:
    transcribed = _transcribed(env, RECENT)
    recorded = add_run(env, OLD, audio=100).id

    await _choose(env, "transcript")
    env.user.find(marker="confirm").click()

    await until(env, lambda: env.user.notify.contains("Deleted the audio of 1 recording."))
    assert not _has_audio(env, transcribed)
    assert _has_audio(env, recorded)
    env.user.find(marker="settings-close").click()
    later = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.user.find(marker="stop").click()
    await until(env, lambda: env.store.load_transcript(later) is not None)
    await until(env, lambda: not _has_audio(env, later))


async def test_after_the_summary_the_audio_goes_once_a_summary_is_written(env: Env) -> None:
    summarized, kept = _transcribed(env, RECENT), _transcribed(env, OLD)
    await _choose(env, "summary")
    env.user.find(marker="settings-close").click()
    await select_run(env, summarized)

    await press(env, f"summarize:{summarized}")

    await until(env, lambda: not _has_audio(env, summarized))
    assert _has_audio(env, kept)


async def test_after_the_export_the_audio_goes_once_the_note_is_saved(
    env: Env, tmp_path: Path
) -> None:
    exported = _transcribed(env, RECENT, RunNotes(summary=SUMMARY))
    kept = _transcribed(env, OLD, RunNotes(summary=SUMMARY))
    await _choose(env, "export")
    env.user.find(marker="settings-close").click()
    env.dialogs.folder = tmp_path / "Texts"
    env.dialogs.folder.mkdir()
    await select_run(env, exported)

    await press(env, f"export:{exported}")
    await press(env, f"save-text:{exported}")

    await until(env, lambda: not _has_audio(env, exported))
    assert _has_audio(env, kept)


async def test_a_recording_whose_transcript_cannot_be_read_keeps_its_audio(env: Env) -> None:
    damaged = _transcribed(env, OLD)
    (env.controller.runs.run_dir(damaged) / "transcript.json").write_text("{", encoding="utf-8")

    await _choose(env, "7d")

    await until(env, lambda: env.controller.cleanup.rule == "7d")
    assert not shows(env.user, "This deletes the audio")
    assert _has_audio(env, damaged)


async def test_a_rule_is_not_changed_while_the_recordings_cannot_be_read(env: Env) -> None:
    _transcribed(env, OLD)
    env.store.switches.runs_error = OSError("The network path was not found")

    await _choose(env, "7d")

    await until(env, lambda: env.user.notify.contains("The network path was not found"))
    assert env.controller.cleanup.rule == "never"
    assert element_of(env.user, "delete-audio-after", ui.select).value == "never"
