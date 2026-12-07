"""The page, driven like a user through NiceGUI's simulated browser."""

import asyncio
import re
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict, Unpack

import numpy as np
import pytest
import soundfile as sf
from engine_targets import echo
from fake_core import PlayingRunner
from fakes import (
    WAIT_S,
    FakeBackend,
    FakeClock,
    FakeHub,
    FakeSummarizer,
    FullDiskWriter,
    make_device,
    read_only_settings,
)
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder, RecorderStatus
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import describe
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import TITLE_MAX, RunNotes, Summary, SummaryModel
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript, Utterance, format_duration
from pyscribe.domain.transcription import PRESETS, ComputeDevice, preset
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Failed, Progress
from pyscribe.engine.hub import Access
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import Runner
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import INFO_FILE, RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.summary.claude_cli import Notes
from pyscribe.ui.controller import LOOK_FIRST_S, AppController, RunView, Saved, Services
from pyscribe.ui.formatting import format_created, transcript_html
from pyscribe.ui.page import PAGE_SIZE, Page, device_choices, device_marker
from pyscribe.ui.theme import BADGES, CSS

NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
MIC = make_device("Mic A", DeviceKind.INPUT, 1000)
SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT, 1000)


@dataclass
class FakeDialogs:
    folder: Path | None = None
    audio: Path | None = None

    async def pick_folder(self, start: Path) -> Path | None:
        del start
        return self.folder

    async def pick_audio_file(self) -> Path | None:
        return self.audio


@dataclass
class FakeClipboard:
    texts: list[str] = field(default_factory=list[str])
    allowed: bool = True

    async def copy(self, text: str) -> bool:
        if self.allowed:
            self.texts.append(text)
        return self.allowed


@dataclass
class Env:
    user: User
    controller: AppController
    jobs: JobManager
    store: RunStore
    clock: FakeClock
    backend: FakeBackend
    dialogs: FakeDialogs
    clipboard: FakeClipboard
    settings_store: SettingsStore
    recorder: Recorder
    summarizer: FakeSummarizer

    @property
    def page(self) -> Page:
        return PAGES[-1]


Play = Callable[[EngineRequest], list[EngineEvent]]
"""What a transcription reports, played in this process (see fake_core.PlayingRunner)."""


def _echo(request: EngineRequest) -> list[EngineEvent]:
    """engine_targets.echo's progress and transcript: one utterance per track."""
    events: list[EngineEvent] = []
    transcript = echo(request, lambda stage, fraction: events.append(Progress(stage, fraction)))
    return [*events, Done(transcript)]


def _hang(request: EngineRequest) -> list[EngineEvent]:
    """Report a stage, then run until aborted, as engine_targets.hang does."""
    del request
    return [Progress("Hanging", 0.1)]


def _boom(request: EngineRequest) -> list[EngineEvent]:
    del request
    return [Failed(describe(RuntimeError("Grafikkarte überhitzt")))]


async def _env(tmp_path: Path, play: Play, hub: FakeHub | None = None) -> AsyncIterator[Env]:
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs"))
    store = RunStore(tmp_path / "runs")
    backend = FakeBackend(devices=[MIC, SPEAKERS])
    clock = FakeClock()
    recorder = Recorder(backend, store, clock=clock, wall_clock=lambda: NOW, pump=None)
    jobs = JobManager(store, now=lambda: NOW)
    summarizer = FakeSummarizer()
    folder_lock = FolderLock(tmp_path / "runs")

    def runner() -> Runner:
        return PlayingRunner(play)

    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=clock),
        recorder=recorder,
        store=store,
        jobs=jobs,
        settings_store=settings_store,
        now=lambda: NOW,
        local_runner=runner,
        summarizer=summarizer,
        stop_summaries=lambda: None,
        hub=(hub or FakeHub()).hub(tmp_path / "models"),
        folder_lock=folder_lock,
        clock=clock.now,
    )
    controller = AppController(services, settings_store.load())
    controller.refresh_devices()
    jobs.start()
    dialogs, clipboard = FakeDialogs(), FakeClipboard()
    PAGES.clear()

    async def build() -> None:
        PAGES.append(Page(controller, dialogs, clipboard))
        await PAGES[-1].render()

    try:
        async with user_simulation(build) as user:
            await user.open("/")
            yield Env(
                user,
                controller,
                jobs,
                store,
                clock,
                backend,
                dialogs,
                clipboard,
                settings_store,
                recorder,
                summarizer,
            )
    finally:
        jobs.shutdown()
        folder_lock.close()


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in _env(tmp_path, _echo):
        yield e


@pytest.fixture
async def hanging_env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in _env(tmp_path, _hang):
        yield e


PAGES: list[Page] = []
"""Every page the simulated browser opened in the running test, the newest last."""


async def settle() -> None:
    """Let NiceGUI run what it scheduled and every page catch up; wait for the calls it started."""
    for _ in range(10):
        await asyncio.sleep(0)
    await _catch_up()
    # One condition, not two in turn: a call that ends starts its folder read in the same step.
    await _poll(lambda: not any(page.reading or page._busy.locked() for page in PAGES))
    for _ in range(10):
        await asyncio.sleep(0)


async def _catch_up() -> None:
    """Have every page take in the latest state now, as its timer would on its next tick.

    Waits for the folder reads that starts, not for a slow recorder call (a test may hold one).
    """
    for page in PAGES:
        await page.tick()
    await _poll(lambda: not any(page.reading for page in PAGES))


async def _until(predicate: Callable[[], bool], deadline_s: float = WAIT_S) -> None:
    """Wait for work done off the event loop, every page catching up as it goes and after it."""
    await _poll(predicate, deadline_s, between=_catch_up)
    await _catch_up()


async def _poll(
    predicate: Callable[[], bool],
    deadline_s: float = WAIT_S,
    between: Callable[[], Awaitable[None]] | None = None,
) -> None:
    for _ in range(int(deadline_s / 0.05)):
        if predicate():
            return
        await asyncio.sleep(0.05)
        if between is not None:
            await between()
    msg = "condition not met"
    raise AssertionError(msg)


async def _start_recording(env: Env) -> str:
    """Select the microphone, press Record, and return the new run's id."""
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    env.user.find(marker="start").click()
    await settle()
    run_id = env.controller.recorder_status().run_id
    assert run_id is not None
    return run_id


async def test_shows_inputs_and_outputs(env: Env) -> None:
    await env.user.should_see("Microphones")
    await env.user.should_see("Speakers (system audio)")
    await env.user.should_see("Mic A")
    await env.user.should_see("Speakers B")
    await env.user.should_see("Nothing recorded yet")
    await env.user.should_see("Ready to record")


async def test_level_meters_move_without_recording(env: Env) -> None:
    def level() -> float:
        meter = env.user.find(marker="level-" + device_marker(MIC.id)).elements.pop()
        assert isinstance(meter, ui.linear_progress)
        return float(meter.value)

    await settle()
    assert level() == 0.0

    env.backend.emit(MIC.id, 0.02, at=env.clock.now(), value=0.3)

    await _until(lambda: level() > 0.5, deadline_s=5)
    assert env.controller.recorder_status().run_id is None


async def test_record_stop_transcribe_and_copy(env: Env) -> None:
    user = env.user
    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle()
    assert env.controller.selected == {MIC.id, SPEAKERS.id}

    user.find(marker="start").click()
    await settle()
    await user.should_see("REC")
    run_id = env.controller.recorder_status().run_id
    assert run_id is not None
    env.clock.advance(3.0)
    env.backend.emit(MIC.id, 3.0, at=env.clock.now())

    user.find(marker="stop").click()
    await settle()
    await _until(lambda: (s := env.jobs.status(run_id)) is not None and s.state is JobState.DONE)
    await user.should_see("Transcribed")
    info = env.store.load_info(run_id)
    assert [t.label for t in info.tracks] == ["Mic", "System"]

    await user.should_see(marker=f"copy:{run_id}")
    user.find(marker=f"copy:{run_id}").click()
    await settle()
    assert len(env.clipboard.texts) == 1
    assert "] Speaker 1: Hallo aus" in env.clipboard.texts[0]
    assert "] Speaker 2: Hallo aus" in env.clipboard.texts[0]
    assert user.notify.contains("copied")


async def test_pause_and_resume(env: Env) -> None:
    user = env.user
    await _start_recording(env)
    await user.should_see("REC")

    user.find(marker="pause").click()
    await settle()
    await user.should_see("PAUSED")
    await user.should_see("Resume")
    user.find(marker="pause").click()
    await settle()
    await user.should_see("Pause")
    user.find(marker="stop").click()
    await settle()
    await user.should_not_see("PAUSED")


async def test_the_entry_of_a_paused_recording_says_paused(env: Env) -> None:
    user = env.user
    run_id = await _start_recording(env)

    user.find(marker="pause").click()
    await settle()

    badge = user.find(marker=f"status:{run_id}").elements.pop()
    assert isinstance(badge, ui.badge)
    assert badge.text == "Paused"
    assert "ps-badge-paused" in badge.classes  # the class the style sheet colours
    assert f".ps-badge-paused {{ background: {BADGES['paused']}" in CSS
    # Quasar's own colour class is `!important` in a cascade layer and would win over the theme.
    assert not any(c.startswith(("bg-", "text-")) for c in badge.classes)
    user.find(marker="stop").click()
    await settle()


async def test_device_can_be_added_while_recording(env: Env) -> None:
    user = env.user
    await _start_recording(env)
    await user.should_see("REC")

    user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle()

    assert env.controller.recorder_status().devices == {MIC.id, SPEAKERS.id}
    user.find(marker="stop").click()
    await settle()


async def test_device_failure_is_reported(env: Env) -> None:
    env.backend.fail_open.add(MIC.id)
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()

    env.user.find(marker="start").click()
    await settle()

    await env.user.should_see("busy")
    assert env.controller.recorder_status().run_id is None


async def test_device_that_fails_to_open_mid_recording_is_not_shown_as_recording(
    env: Env,
) -> None:
    user = env.user
    user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle()
    user.find(marker="start").click()
    await settle()
    env.backend.fail_open.add(MIC.id)

    user.find(marker=device_marker(MIC.id)).click()
    await settle()

    await user.should_see("busy")
    assert env.controller.recorder_status().devices == {SPEAKERS.id}
    assert MIC.id not in env.controller.selected
    user.find(marker="stop").click()
    await settle()


async def test_disconnected_device_is_flagged(env: Env) -> None:
    user = env.user
    await _start_recording(env)
    await user.should_see("REC")

    env.backend.streams[MIC.id].active = False  # the recorder's stream died: headset unplugged

    # Only the page's periodic tick notices this, so wait for it rather than for a click's refresh.
    await _until(lambda: user.notify.contains("Mic A disconnected"), deadline_s=10)
    await settle()
    await user.should_see("DISCONNECTED")

    env.clock.advance(RECONNECT_EVERY_S)  # the recorder opens the device again ...
    env.recorder.pump()
    env.backend.emit(MIC.id, 0.1, at=env.clock.now())  # ... and audio arrives
    env.recorder.pump()
    await _until(lambda: user.notify.contains("Mic A is back"), deadline_s=10)
    await settle()
    await user.should_not_see("DISCONNECTED")
    user.find(marker="stop").click()
    await settle()


async def test_recording_that_cannot_write_is_reported(env: Env) -> None:
    user = env.user
    await _start_recording(env)
    session = env.recorder._session
    assert session is not None
    session.tracks[0].writer.close()
    session.tracks[0].writer = FullDiskWriter()

    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.recorder.pump()

    await _until(lambda: user.notify.contains("cannot write the audio files"), deadline_s=10)
    await user.should_see("STOPPED")
    run_id = session.run_id
    user.find(marker="stop").click()
    await settle()
    await user.should_not_see("STOPPED")
    assert env.store.load_info(run_id).state is RecordingState.INTERRUPTED


async def test_abort_running_transcription(hanging_env: Env) -> None:
    env = hanging_env
    user = env.user
    env.controller.set_auto_transcribe(enabled=False)
    await _start_recording(env)
    await user.should_see("REC")
    run_id = env.controller.recorder_status().run_id
    assert run_id is not None
    user.find(marker="stop").click()
    await settle()
    await user.should_see("Recorded")

    user.find(marker=f"transcribe:{run_id}").click()
    await settle()
    await _until(lambda: (s := env.jobs.status(run_id)) is not None and s.stage == "Hanging")
    await user.should_see(marker=f"abort:{run_id}")
    user.find(marker=f"abort:{run_id}").click()
    await settle()

    await _until(
        lambda: (s := env.jobs.status(run_id)) is not None and s.state is JobState.CANCELLED
    )
    await user.should_see("Aborted")


async def test_settings_switch_to_remote_worker(env: Env) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle()
    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle()
    assert env.controller.transcription.backend == "local"  # nothing to use before its URL is saved
    await user.should_see(marker="remote-url")
    user.find(marker="remote-url").type("http://gpu-box:41738")
    await settle()
    user.find(marker="remote-token").type("abc")
    await settle()
    user.find(marker="remote-save").click()
    await settle()

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url, saved.remote_token) == (
        "remote",
        "http://gpu-box:41738",
        "abc",
    )


async def test_remote_worker_and_device_are_chosen_separately(env: Env) -> None:
    user = env.user
    env.controller.set_remote("http://gpu-box:41738", "")
    user.find(marker="settings").click()
    await settle()

    user.find(marker="compute-device").click()
    user.find("Processor (CPU)").click()
    await settle()

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.options.device) == ("remote", ComputeDevice.CPU)
    await user.should_see(marker="remote-url")


async def test_add_audio_file_imports_and_transcribes(env: Env, tmp_path: Path) -> None:
    source = tmp_path / "Vorlesung ä.flac"
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    env.dialogs.audio = source

    env.user.find(marker="add-file").click()
    await settle()

    await _until(lambda: any(s.state is JobState.DONE for s in env.jobs.statuses().values()))
    await env.user.should_see("Transcribed")
    run = env.store.list_runs()[0]
    assert run.info is not None
    assert run.info.source == "import"
    assert run.info.tracks[0].device_name == "Vorlesung ä.flac"


async def test_change_save_folder(env: Env, tmp_path: Path) -> None:
    env.dialogs.folder = tmp_path / "anderer Ordner"
    env.dialogs.folder.mkdir()  # folder dialogs only return existing folders

    env.user.find(marker="browse").click()
    await settle()

    await env.user.should_see("anderer Ordner")
    assert env.settings_store.load().save_dir == tmp_path / "anderer Ordner"
    assert env.store.root == tmp_path / "anderer Ordner"


async def test_switch_shows_the_saved_value_when_saving_fails(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle()

    monkeypatch.setattr(env.settings_store, "save", read_only_settings)
    user.find(marker="diarize").click()
    await settle()

    assert user.notify.contains("read-only")
    [switch] = user.find(marker="diarize").elements
    assert isinstance(switch, ui.switch)
    assert switch.value is True  # what is saved, not what was clicked


async def test_missing_transcript_is_explained_instead_of_copied(env: Env) -> None:
    user = env.user
    run_id = await _transcribed_recording(env)
    (env.store.run_dir(run_id) / "transcript.json").unlink()  # e.g. deleted in Explorer

    user.find(marker=f"run:{run_id}").click()
    await settle()

    await user.should_see("transcript file is missing")
    await user.should_not_see(marker=f"copy:{run_id}")


async def _transcribed_recording(env: Env) -> str:
    user = env.user
    run_id = await _start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    user.find(marker="stop").click()
    await settle()
    await _until(lambda: (s := env.jobs.status(run_id)) is not None and s.state is JobState.DONE)
    await user.should_see("Transcribed")
    return run_id


async def test_entry_can_be_transcribed_again_with_another_model(env: Env) -> None:
    run_id = await _transcribed_recording(env)

    env.user.find(marker=f"transcribe-with:{run_id}:multilingual-large-v3").click()
    await settle()

    await _until(
        lambda: (
            (s := env.jobs.status(run_id)) is not None
            and (s.state, s.model) == (JobState.DONE, "multilingual-large-v3")
        )
    )
    assert env.controller.transcription.options.model == "german-turbo"


async def test_audio_and_then_the_whole_entry_can_be_deleted(env: Env) -> None:
    user = env.user
    run_id = await _transcribed_recording(env)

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

    assert not env.store.run_dir(run_id).exists()
    await user.should_not_see(marker=f"run:{run_id}")


async def test_running_recording_shows_no_stale_duration(env: Env) -> None:
    user = env.user
    await _start_recording(env)
    env.clock.advance(5.0)
    await settle()

    await user.should_see("REC")
    await user.should_not_see("0:00 · Mic")  # the clock in the header is the live duration
    user.find(marker="stop").click()
    await settle()


async def test_invalid_worker_url_is_explained_and_kept_for_fixing(env: Env) -> None:
    user = env.user
    user.find(marker="settings").click()
    await settle()
    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle()
    user.find(marker="remote-url").type("gpu-box:41738")
    await settle()

    user.find(marker="remote-save").click()
    await settle()

    assert user.notify.contains("must start with http")
    [field] = user.find(marker="remote-url").elements
    assert isinstance(field, ui.input)
    assert field.value == "gpu-box:41738"  # still there to correct


async def test_a_summary_names_the_entry_and_can_be_copied(env: Env) -> None:
    user = env.user
    run_id = await _transcribed_recording(env)

    user.find(marker=f"summarize:{run_id}").click()

    await _until(lambda: user.notify.contains("Summary of 'Plan für Q1' ready"), deadline_s=10)
    await settle()
    await user.should_see("Plan für Q1")  # the title, in the list and the heading
    await user.should_see("Summarize again")
    await user.should_see(marker=f"summary:{run_id}")
    user.find(marker=f"copy-summary:{run_id}").click()
    await settle()
    assert env.clipboard.texts[-1] == "## Summary\n\nÜbersicht."


async def test_a_failed_summary_explains_why(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    env.summarizer.error = "Not logged in · Please run /login"

    env.user.find(marker=f"summarize:{run_id}").click()

    await _until(lambda: env.user.notify.contains("Not logged in"), deadline_s=10)
    assert env.store.load_notes(run_id).summary is None


async def test_the_markdown_note_is_copied(env: Env) -> None:
    run_id = await _transcribed_recording(env)

    env.user.find(marker=f"copy-md:{run_id}").click()
    await settle()

    note = env.clipboard.texts[-1]
    assert note.startswith("---\ntitle: ")
    assert "## Transcript\n\n**Speaker 1**" in note
    assert env.user.notify.contains("Markdown note copied")


async def test_an_entry_can_be_renamed(env: Env) -> None:
    user = env.user
    run_id = await _transcribed_recording(env)

    title = user.find(marker=f"title:{run_id}")
    title.type("Weekly sync")
    title.trigger("blur")
    await settle()

    assert env.store.load_notes(run_id).title == "Weekly sync"
    await user.should_see("Weekly sync")


def _old_runs(env: Env, count: int) -> list[str]:
    ids = []
    for day in range(count):
        created = NOW.replace(day=1 + day)
        run_id, _ = env.store.create_run_dir(created)
        env.store.save_info(
            RunInfo(
                id=run_id,
                created=created,
                duration_s=60,
                state=RecordingState.COMPLETE,
                tracks=(),
            )
        )
        ids.append(run_id)
    return ids


async def test_older_recordings_are_behind_show_more(env: Env) -> None:
    user = env.user
    ids = _old_runs(env, PAGE_SIZE + 3)
    user.find(marker="refresh-runs").click()
    await settle()

    oldest = ids[0]
    await user.should_not_see(marker=f"run:{oldest}")
    user.find(marker="show-more").click()
    await settle()

    await user.should_see(marker=f"run:{oldest}")
    await user.should_not_see(marker="show-more")


async def test_search_narrows_the_list(env: Env) -> None:
    user = env.user
    first, second = _old_runs(env, 2)
    env.store.save_notes(second, RunNotes(title="Budget review"))
    user.find(marker="refresh-runs").click()
    await settle()

    user.find(marker="search").type("budget")
    await _until(lambda: _shown(user, first) is False, deadline_s=5)

    await user.should_see(marker=f"run:{second}")


def _shown(user: User, run_id: str) -> bool:
    try:
        user.find(marker=f"run:{run_id}")
    except AssertionError:
        return False
    return True


@pytest.fixture
async def env_without_token(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in _env(tmp_path, _echo, FakeHub(token=None)):
        yield e


async def test_a_missing_hugging_face_token_is_flagged_and_fixed_in_settings(
    env_without_token: Env,
) -> None:
    user = env_without_token.user
    await user.should_see(marker="setup-needed")

    user.find(marker="setup-needed").click()
    await settle()
    await user.should_see(marker="speaker-setup")
    user.find(marker="hf-token").type("hf_fixture")
    user.find(marker="hf-save").click()

    await _until(lambda: user.notify.contains("Speaker separation is ready"), deadline_s=10)
    await settle()
    await user.should_not_see(marker="setup-needed")
    await user.should_not_see(marker="speaker-setup")


async def test_the_first_model_download_is_announced(env: Env) -> None:
    await env.user.should_see(marker="model-download")
    await env.user.should_see("about 1.6 GB")


@pytest.fixture
async def failing_env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in _env(tmp_path, _boom):
        yield e


async def test_a_failed_transcription_shows_its_error(failing_env: Env) -> None:
    env = failing_env
    run_id = await _start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())

    env.user.find(marker="stop").click()
    await settle()

    await _until(lambda: (s := env.jobs.status(run_id)) is not None and s.state is JobState.FAILED)
    await env.user.should_see(marker=f"error:{run_id}")
    await env.user.should_see("Grafikkarte überhitzt")
    await env.user.should_see("Failed")


async def test_an_unreadable_entry_is_listed_with_its_problem(env: Env) -> None:
    user = env.user
    run_id, path = env.store.create_run_dir(NOW)
    (path / INFO_FILE).write_text("{broken", encoding="utf-8")
    user.find(marker="refresh-runs").click()
    await settle()

    user.find(marker=f"run:{run_id}").click()
    await settle()

    await user.should_see(f"{INFO_FILE} in")
    await user.should_see("cannot be read")
    labels = [e for e in user.find(run_id).elements if type(e) is ui.label and e.text == run_id]
    assert len(labels) == 3  # title and date in the list, the heading line


async def test_a_search_without_a_hit_says_so(env: Env) -> None:
    _old_runs(env, 1)
    env.user.find(marker="refresh-runs").click()
    await settle()

    env.user.find(marker="search").type("zzz")

    await env.user.should_see("No recording matches.")


async def test_missing_devices_are_said_to_be_missing(env: Env) -> None:
    env.backend.devices.clear()

    env.user.find(marker="refresh-devices").click()
    await settle()

    await env.user.should_see("No devices found.")
    await env.user.should_not_see("Mic A")


async def test_a_device_that_cannot_be_metered_shows_why(env: Env) -> None:
    env.backend.fail_open.add(MIC.id)

    env.user.find(marker="refresh-devices").click()
    await settle()

    await env.user.should_see("No level: Device Mic A is busy")


async def test_a_folder_that_cannot_be_listed_is_explained(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable() -> None:
        msg = "folder unreadable"
        raise OSError(msg)

    monkeypatch.setattr(env.controller, "runs", unreadable)

    env.user.find(marker="refresh-runs").click()
    await settle()

    assert env.user.notify.contains("folder unreadable")
    await env.user.should_not_see("Nothing recorded yet")


@pytest.fixture
async def env_with_model(tmp_path: Path) -> AsyncIterator[Env]:
    cached = {("distil-whisper/distil-large-v3.5-ct2", "model.bin")}
    async for e in _env(tmp_path, _echo, FakeHub(cached=cached)):
        yield e


async def test_no_download_is_announced_for_a_model_that_is_there(env_with_model: Env) -> None:
    env = env_with_model
    await env.user.should_see(marker="model-download")  # the default model is not downloaded

    env.controller.set_language("en")
    env.user.find(marker="refresh-runs").click()
    await settle()

    await env.user.should_not_see(marker="model-download")
    await env.user.should_see("Ready to record")


@pytest.fixture
def rejecting_hub() -> FakeHub:
    return FakeHub(token=None, access=Access.REJECTED)


@pytest.fixture
async def env_rejecting_token(tmp_path: Path, rejecting_hub: FakeHub) -> AsyncIterator[Env]:
    async for e in _env(tmp_path, _echo, rejecting_hub):
        yield e


async def test_a_rejected_hugging_face_token_is_explained_and_not_stored(
    env_rejecting_token: Env, rejecting_hub: FakeHub
) -> None:
    user = env_rejecting_token.user
    user.find(marker="setup-needed").click()
    await settle()
    user.find(marker="hf-token").type("hf_mistyped")

    user.find(marker="hf-save").click()

    await _until(lambda: user.notify.contains("not valid"), deadline_s=10)
    assert rejecting_hub.stored == []
    await user.should_see(marker="setup-needed")


async def test_confirming_with_nothing_pending_deletes_nothing(env: Env) -> None:
    [run_id] = _old_runs(env, 1)

    await env.page.confirm()
    await settle()

    assert env.store.run_dir(run_id).exists()


async def test_new_devices_wait_for_the_end_of_a_recording(env: Env) -> None:
    await _start_recording(env)

    env.user.find(marker="refresh-devices").click()

    await _until(lambda: env.user.notify.contains("Newly plugged devices"), deadline_s=10)
    assert env.controller.recorder_status().run_id is not None
    env.user.find(marker="stop").click()
    await settle()


async def test_a_failing_device_search_is_reported(env: Env) -> None:
    env.backend.list_error = OSError("audio service down")

    env.user.find(marker="refresh-devices").click()

    await _until(lambda: env.user.notify.contains("audio service down"), deadline_s=10)


class _SlowSummarizer:
    """Holds the first summary until released, like a Claude that takes a while."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def summarize(self, transcript: str, model: SummaryModel, *, language: str) -> Notes:
        del transcript, model, language
        self.calls += 1
        self.started.set()
        assert self.release.wait(timeout=10)
        return Notes("T", "## Summary\n\nM")


async def test_a_second_summary_request_is_refused_while_one_runs(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    slow = _SlowSummarizer()
    env.controller._s = replace(env.controller._s, summarizer=slow)
    first = asyncio.create_task(env.page.summarize(run_id))
    await _poll(slow.started.is_set, deadline_s=10)

    await env.page.summarize(run_id)  # another window (or tab) pressing Summarize

    assert env.user.notify.contains("already summarizing this recording")
    slow.release.set()
    await first
    assert slow.calls == 1
    assert env.store.load_notes(run_id).summary is not None


async def test_a_transcript_that_vanished_is_not_copied(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    (env.store.run_dir(run_id) / "transcript.json").unlink()

    env.user.find(marker=f"copy:{run_id}").click()
    await settle()

    assert env.user.notify.contains("missing or unreadable")
    assert env.clipboard.texts == []


async def test_a_note_that_cannot_be_built_is_explained_instead_of_copied(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await _transcribed_recording(env)

    def unreadable(run_id: str) -> str:
        msg = f"cannot read {run_id}"
        raise OSError(msg)

    monkeypatch.setattr(env.controller, "markdown", unreadable)
    env.user.find(marker=f"copy-md:{run_id}").click()
    await settle()

    assert env.user.notify.contains(f"cannot read {run_id}")
    assert env.clipboard.texts == []


async def test_cancelled_dialogs_change_nothing(env: Env, tmp_path: Path) -> None:
    env.user.find(marker="browse").click()
    await settle()
    env.user.find(marker="add-file").click()
    await settle()

    assert env.controller.save_dir == tmp_path / "runs"
    assert env.store.list_runs() == []


async def test_a_file_that_cannot_be_read_is_explained(env: Env, tmp_path: Path) -> None:
    broken = tmp_path / "kaputt.flac"
    broken.write_bytes(b"not audio")
    env.dialogs.audio = broken

    env.user.find(marker="add-file").click()

    await _until(lambda: env.user.notify.contains("kaputt.flac"), deadline_s=10)
    assert env.store.list_runs() == []


async def test_progress_stays_put_when_the_job_list_is_empty_for_a_moment(
    hanging_env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = hanging_env
    run_id = await _start_recording(env)
    env.user.find(marker="stop").click()
    await settle()
    await _until(lambda: (s := env.jobs.status(run_id)) is not None and s.stage == "Hanging")
    await env.user.should_see("Hanging")

    monkeypatch.setattr(env.controller, "job_statuses", dict)
    await env.page.tick()
    await settle()

    await env.user.should_see("Hanging")
    env.user.find(marker=f"abort:{run_id}").click()
    await settle()


async def test_selecting_a_recording_reads_the_folder_once(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cost driver: recordings read from disk; the detail pane needs only the selected one."""
    ids = _old_runs(env, 20)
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


# What the page shows, enables and notifies, seen through the simulated browser ------------------

NO_MATCH = "No recording matches."
MISSING_TRANSCRIPT = "The transcript file is missing or unreadable."
SIZE_LABEL = re.compile(r"\d+(\.\d)? (B|kB|MB)")


def _labels(user: User) -> list[str]:
    return [e.text for e in user.find(kind=ui.label).elements]


def _element[T: ui.element](user: User, marker: str, kind: type[T]) -> T:
    [element] = user.find(marker=marker).elements
    assert isinstance(element, kind)
    return element


def _has(user: User, marker: str) -> bool:
    try:
        user.find(marker=marker)
    except AssertionError:
        return False
    return True


def _enabled(user: User, marker: str) -> bool:
    return bool(_element(user, marker, ui.button).enabled)


def _progress_bars(user: User) -> int:
    return len(user.find(kind=ui.linear_progress).elements)


def _shown_runs(user: User, ids: list[str]) -> list[str]:
    return [run_id for run_id in ids if _shown(user, run_id)]


def _transcript() -> Transcript:
    long = Utterance(start=0, end=1, speaker="Speaker 1", text=" ".join(["wort"] * 1200))
    short = Utterance(start=1, end=2, speaker="Speaker 2", text="delta epsilon")
    return Transcript(utterances=(long, short), model="m", language="de")


def _done(model: str = "german-turbo") -> JobStatus:
    return JobStatus(state=JobState.DONE, stage="Done", progress=1.0, model=model)


class RunFields(TypedDict, total=False):
    audio: int
    transcript: Transcript
    status: JobStatus
    notes: RunNotes
    names: tuple[str, ...]
    source: Literal["recording", "import"]
    audio_deleted: bool


def _add_run(env: Env, day: int, /, **fields: Unpack[RunFields]) -> RunInfo:
    """Store a recording of 1:02:05 on the given day of the month, with what `fields` name."""
    created = NOW.replace(day=day)
    run_id, path = env.store.create_run_dir(created)
    source = fields.get("source", "recording")
    kind = TrackKind.FILE if source == "import" else TrackKind.INPUT
    tracks = tuple(
        TrackInfo(file=f"track{n}.wav", label="Mic", kind=kind, device_name=name, sample_rate=1000)
        for n, name in enumerate(fields.get("names", ("Mic A",)))
    )
    if audio := fields.get("audio", 0):
        (path / tracks[0].file).write_bytes(b"x" * audio)
    info = RunInfo(
        id=run_id,
        created=created,
        duration_s=3725,
        state=RecordingState.COMPLETE,
        tracks=tracks,
        source=source,
        audio_deleted=fields.get("audio_deleted", False),
    )
    env.store.save_info(info)
    if (transcript := fields.get("transcript")) is not None:
        env.store.save_transcript(run_id, transcript)
    if (notes := fields.get("notes")) is not None:
        env.store.save_notes(run_id, notes)
    if (status := fields.get("status")) is not None:
        env.store.save_status(run_id, status)
        env.jobs.load_existing()
    return info


async def _select(env: Env, run_id: str) -> None:
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{run_id}").click()
    await settle()


async def _open_settings(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle()


@pytest.mark.parametrize(
    ("count", "button"),
    [
        (12, None),
        (13, "Show 1 older"),
        (14, "Show 2 older"),
        (24, "Show 12 older"),
        (25, "Show 12 older"),
    ],
)
async def test_the_list_starts_with_twelve_recordings(
    env: Env, count: int, button: str | None
) -> None:
    ids = _old_runs(env, count)
    env.user.find(marker="refresh-runs").click()
    await settle()

    assert _shown_runs(env.user, ids) == ids[-12:]  # the newest twelve
    if button is None:
        assert not _has(env.user, "show-more")
    else:
        assert _element(env.user, "show-more", ui.button).text == button


async def test_show_older_adds_one_page(env: Env) -> None:
    ids = _old_runs(env, 25)
    env.user.find(marker="refresh-runs").click()
    await settle()

    env.user.find(marker="show-more").click()
    await settle()

    assert _shown_runs(env.user, ids) == ids[-24:]
    assert _element(env.user, "show-more", ui.button).text == "Show 1 older"


async def test_a_new_search_starts_again_at_the_first_page(env: Env) -> None:
    user = env.user
    ids = _old_runs(env, 25)
    user.find(marker="refresh-runs").click()
    await settle()
    user.find(marker="show-more").click()
    await settle()
    assert len(_shown_runs(user, ids)) == 24

    user.find(marker="search").type("2026")  # matches every recording

    await _until(lambda: len(_shown_runs(user, ids)) == 12, deadline_s=5)
    assert _element(user, "show-more", ui.button).text == "Show 12 older"


async def test_on_open_the_newest_recording_is_selected_and_highlighted(env: Env) -> None:
    user = env.user
    oldest, middle, newest = _old_runs(env, 3)

    await user.open("/")

    await user.should_see(marker=f"title:{newest}")
    assert not _has(user, f"title:{middle}")
    assert not _has(user, f"title:{oldest}")
    await user.should_not_see("Ready to record")
    assert "selected" in _element(user, f"run:{newest}", ui.element).classes
    assert "selected" not in _element(user, f"run:{middle}", ui.element).classes
    assert "selected" not in _element(user, f"run:{oldest}", ui.element).classes


async def test_the_highlight_follows_the_selection(env: Env) -> None:
    user = env.user
    older, newer = _old_runs(env, 2)
    await user.open("/")

    user.find(marker=f"run:{older}").click()
    await settle()

    assert "selected" in _element(user, f"run:{older}", ui.element).classes
    assert "selected" not in _element(user, f"run:{newer}", ui.element).classes
    assert _has(user, f"title:{older}")
    assert not _has(user, f"title:{newer}")


async def test_record_needs_an_idle_recorder_and_a_selected_device(env: Env) -> None:
    user = env.user
    assert not _enabled(user, "start")
    assert not _enabled(user, "pause")
    assert not _enabled(user, "stop")

    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    assert _enabled(user, "start")

    user.find(marker="start").click()
    await settle()
    assert not _enabled(user, "start")
    assert _enabled(user, "pause")
    assert _enabled(user, "stop")

    user.find(marker="stop").click()
    await settle()
    assert _enabled(user, "start")


async def test_the_no_match_message_comes_and_goes_with_the_search(env: Env) -> None:
    user = env.user
    _old_runs(env, 1)
    user.find(marker="refresh-runs").click()
    await settle()
    assert NO_MATCH not in _labels(user)

    user.find(marker="search").type("zzz")
    await _until(lambda: NO_MATCH in _labels(user), deadline_s=5)

    user.find(marker="search").clear()
    await _until(lambda: NO_MATCH not in _labels(user), deadline_s=5)


async def test_a_search_matches_the_date_and_the_id_not_only_the_title(env: Env) -> None:
    user = env.user
    first = _add_run(env, 1, notes=RunNotes(title="Alpha"))
    second = _add_run(env, 2, notes=RunNotes(title="Beta"))
    user.find(marker="refresh-runs").click()
    await settle()

    user.find(marker="search").type(format_created(second.created))
    await _until(lambda: not _shown(user, first.id), deadline_s=5)
    assert _shown(user, second.id)

    user.find(marker="search").clear()
    user.find(marker="search").type(first.id)
    await _until(lambda: not _shown(user, second.id), deadline_s=5)
    assert _shown(user, first.id)


def _icon_names(user: User, marker: str) -> list[str]:
    row = _element(user, marker, ui.element)
    return [str(e.props["name"]) for e in row.descendants() if isinstance(e, ui.icon)]


async def test_a_selected_device_shows_a_checked_box(env: Env) -> None:
    user = env.user
    assert "check_box_outline_blank" in _icon_names(user, device_marker(MIC.id))
    assert "check_box" not in _icon_names(user, device_marker(MIC.id))

    user.find(marker=device_marker(MIC.id)).click()
    await settle()

    assert "check_box" in _icon_names(user, device_marker(MIC.id))
    assert "check_box_outline_blank" not in _icon_names(user, device_marker(MIC.id))
    assert "check_box" not in _icon_names(user, device_marker(SPEAKERS.id))
    assert "check_box_outline_blank" in _icon_names(user, device_marker(SPEAKERS.id))


async def test_a_running_transcription_shows_progress_until_it_is_aborted(
    hanging_env: Env,
) -> None:
    env = hanging_env
    user = env.user
    run_id = await _start_recording(env)
    bars = _progress_bars(user)  # the level meters
    user.find(marker="stop").click()
    await settle()

    await _until(lambda: _progress_bars(user) == bars + 1, deadline_s=10)
    await _until(lambda: "Hanging (10 %)" in _labels(user), deadline_s=10)

    user.find(marker=f"abort:{run_id}").click()
    await settle()
    await _until(lambda: _progress_bars(user) == bars, deadline_s=10)
    assert "Hanging (10 %)" not in _labels(user)


async def test_a_finished_job_shows_no_progress_and_a_cancelled_one_no_error(env: Env) -> None:
    user = env.user
    bars = _progress_bars(user)
    cancelled = JobStatus(state=JobState.CANCELLED, stage="Stale stage", error="Stale reason")
    info = _add_run(env, 1, status=cancelled)

    await _select(env, info.id)

    assert _progress_bars(user) == bars
    assert "Stale stage" not in _labels(user)
    assert "Stale reason" not in _labels(user)
    assert not _has(user, f"error:{info.id}")


async def test_a_failed_job_shows_its_error_and_nothing_else_of_the_job(env: Env) -> None:
    user = env.user
    bars = _progress_bars(user)
    failed = JobStatus(state=JobState.FAILED, stage="Stale stage", error="Out of memory")
    info = _add_run(env, 1, status=failed)

    await _select(env, info.id)

    assert "Out of memory" in _labels(user)
    assert _progress_bars(user) == bars


async def test_the_transcript_is_shown_when_it_exists_or_the_job_is_done(env: Env) -> None:
    user = env.user
    plain = _add_run(env, 1)
    stored = _add_run(env, 2, transcript=_transcript())
    lost = _add_run(env, 3, status=_done())

    await _select(env, plain.id)
    assert not _has(user, f"text:{plain.id}")
    assert MISSING_TRANSCRIPT not in _labels(user)
    assert "Transcript" not in _labels(user)

    await _select(env, stored.id)
    assert _element(user, f"text:{stored.id}", ui.html).content == transcript_html(_transcript())
    assert MISSING_TRANSCRIPT not in _labels(user)

    await _select(env, lost.id)
    assert MISSING_TRANSCRIPT in _labels(user)
    assert not _has(user, f"text:{lost.id}")


async def test_details_that_cannot_be_read_leave_the_transcript_unreadable(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    info = _add_run(env, 1, transcript=_transcript(), status=_done())

    def unreadable(run_id: str) -> None:
        msg = f"cannot read {run_id}"
        raise OSError(msg)

    monkeypatch.setattr(env.controller, "details", unreadable)
    await _select(env, info.id)

    assert user.notify.contains(f"cannot read {info.id}")
    assert MISSING_TRANSCRIPT in _labels(user)
    assert not _has(user, f"text:{info.id}")


async def test_the_title_field_holds_the_title_of_a_titled_recording(env: Env) -> None:
    user = env.user
    titled = _add_run(env, 1, notes=RunNotes(title="Budget review"))
    plain = _add_run(env, 2)

    await _select(env, titled.id)
    field = _element(user, f"title:{titled.id}", ui.input)
    assert field.value == "Budget review"

    await _select(env, plain.id)
    field = _element(user, f"title:{plain.id}", ui.input)
    assert field.value == ""
    assert field.props["placeholder"] == format_created(plain.created)


async def test_enter_in_the_title_field_leaves_it_so_the_title_is_saved(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    info = _add_run(env, 1)
    await _select(env, info.id)
    calls: list[tuple[ui.element, str]] = []

    def record(self: ui.element, name: str, *args: object, **kwargs: object) -> None:
        del args, kwargs
        calls.append((self, name))

    monkeypatch.setattr(ui.input, "run_method", record)
    field = _element(user, f"title:{info.id}", ui.input)

    user.find(marker=f"title:{info.id}").trigger("keydown.enter")

    assert calls == [(field, "blur")]


async def test_the_stats_row_describes_a_transcribed_recording(env: Env) -> None:
    user = env.user
    info = _add_run(env, 1, audio=2500, transcript=_transcript(), status=_done())

    await _select(env, info.id)

    assert {"Transcribed", "1,202 words", "2 speakers", "2.5 kB"} <= set(_labels(user))


async def test_the_stats_row_of_an_untranscribed_recording_has_no_word_counts(env: Env) -> None:
    user = env.user
    info = _add_run(env, 1, audio=1000)

    await _select(env, info.id)

    labels = _labels(user)
    assert {"Recorded", "1.0 kB"} <= set(labels)
    assert not [label for label in labels if label.endswith(("words", "speakers"))]


async def test_the_stats_row_omits_the_size_of_deleted_audio(env: Env) -> None:
    user = env.user
    info = _add_run(env, 1, transcript=_transcript(), status=_done(), audio_deleted=True)

    await _select(env, info.id)

    labels = _labels(user)
    assert {"Transcribed", "1,202 words", "2 speakers"} <= set(labels)
    assert not [label for label in labels if SIZE_LABEL.fullmatch(label)]


async def test_the_transcribe_button_says_again_only_after_a_transcription(env: Env) -> None:
    user = env.user
    fresh = _add_run(env, 1)
    done = _add_run(env, 2, transcript=_transcript(), status=_done())
    failed = _add_run(env, 3, status=JobStatus(state=JobState.FAILED, error="x"))

    texts = {}
    for info in (fresh, done, failed):
        await _select(env, info.id)
        texts[info.id] = _element(user, f"transcribe:{info.id}", ui.dropdown_button).text

    assert texts == {fresh.id: "Transcribe", done.id: "Transcribe again", failed.id: "Transcribe"}


async def test_delete_audio_is_offered_only_for_a_transcribed_recording_with_audio(
    env: Env,
) -> None:
    user = env.user
    untranscribed = _add_run(env, 1, audio=100)
    transcribed = _add_run(env, 2, audio=100, transcript=_transcript(), status=_done())
    deleted = _add_run(env, 3, transcript=_transcript(), status=_done(), audio_deleted=True)

    offered = {}
    for info in (untranscribed, transcribed, deleted):
        await _select(env, info.id)
        assert _has(user, f"delete:{info.id}")
        offered[info.id] = _has(user, f"delete-audio:{info.id}")

    assert offered == {untranscribed.id: False, transcribed.id: True, deleted.id: False}


async def test_the_summary_is_shown_as_markdown(env: Env) -> None:
    user = env.user
    summary = Summary(markdown="## Plan\n\nBudget **ok**", model="sonnet", created=NOW)
    info = _add_run(env, 1, transcript=_transcript(), notes=RunNotes(summary=summary))

    await _select(env, info.id)

    markdown = [e.content for e in user.find(kind=ui.markdown).elements]
    assert markdown == ["## Plan\n\nBudget **ok**"]


async def test_opening_the_settings_shows_what_is_saved_now(env: Env) -> None:
    user = env.user
    env.controller.set_auto_transcribe(enabled=False)
    env.controller.set_summary_model("sonnet")

    await _open_settings(env)

    assert env.page.settings_box.value  # the dialog itself is always in the page; this is open
    assert _element(user, "auto-transcribe", ui.switch).value is False
    assert _element(user, "summary-model", ui.select).value == "sonnet"


async def test_a_changed_language_changes_the_model_choices(env: Env) -> None:
    user = env.user
    await _open_settings(env)
    assert set(_element(user, "model", ui.select).options) == {
        "german-turbo",
        "swiss-german",
        "parakeet-cpu",
        "multilingual-large-v3",
    }

    user.find(marker="language").click()
    user.find("English").click()
    await settle()

    model = _element(user, "model", ui.select)
    assert set(model.options) == {"english-distil", "english-parakeet", "multilingual-large-v3"}
    assert model.value == "english-distil"


async def test_a_changed_model_changes_the_model_note(env: Env) -> None:
    user = env.user
    await _open_settings(env)
    assert preset("german-turbo").note in _labels(user)

    user.find(marker="model").click()
    user.find(preset("parakeet-cpu").label).click()
    await settle()

    assert env.controller.transcription.options.model == "parakeet-cpu"
    assert preset("parakeet-cpu").note in _labels(user)
    assert preset("german-turbo").note not in _labels(user)
    assert PRESETS[2].id == "parakeet-cpu"


async def test_the_hugging_face_token_is_hidden_until_toggled(env_without_token: Env) -> None:
    user = env_without_token.user
    await _open_settings(env_without_token)
    token = _element(user, "hf-token", ui.input)
    assert token.props["type"] == "password"

    user.find("visibility_off").click()
    assert token.props["type"] == "text"
    user.find("visibility").click()
    assert token.props["type"] == "password"


async def test_the_worker_token_is_hidden_until_toggled(env: Env) -> None:
    user = env.user
    await _open_settings(env)
    user.find(marker="backend").click()
    user.find("Remote worker").click()
    await settle()
    token = _element(user, "remote-token", ui.input)
    assert token.props["type"] == "password"

    user.find("visibility_off").click()
    assert token.props["type"] == "text"
    user.find("visibility").click()
    assert token.props["type"] == "password"


async def test_the_setup_chip_goes_when_a_setting_makes_speakers_ready(
    env_without_token: Env,
) -> None:
    user = env_without_token.user
    await user.should_see(marker="setup-needed")
    await _open_settings(env_without_token)

    user.find(marker="diarize").click()
    await settle()

    assert not _has(user, "setup-needed")


async def test_subtitles_show_date_duration_and_source(env: Env) -> None:
    user = env.user
    recorded = _add_run(env, 1, transcript=_transcript(), status=_done(), names=("Mic A", "B"))
    imported = _add_run(env, 2, source="import", names=("a.flac", "b.flac"), audio_deleted=True)

    await _select(env, recorded.id)
    created = format_created(recorded.created)
    assert "1:02:05" in _labels(user)  # the list entry: its date is its title already
    assert f"{created} · 1:02:05 · Mic, Mic · german-turbo" in _labels(user)  # the heading

    await _select(env, imported.id)
    created = format_created(imported.created)
    assert f"{created} · 1:02:05 · imported from a.flac, b.flac · audio deleted" in _labels(user)
    assert format_duration(imported.duration_s) == "1:02:05"


async def test_the_subtitles_of_a_running_recording_have_no_duration(env: Env) -> None:
    user = env.user
    await _start_recording(env)
    env.clock.advance(5.0)

    created = format_created(NOW)
    await _until(lambda: f"{created} · Mic" in _labels(user), deadline_s=5)
    assert [label for label in _labels(user) if " · " in label] == [f"{created} · Mic"]
    user.find(marker="stop").click()
    await settle()


async def test_renaming_shows_the_title_in_the_list_at_once(env: Env) -> None:
    user = env.user
    info = _add_run(env, 1)
    await _select(env, info.id)

    title = user.find(marker=f"title:{info.id}")
    title.type("Weekly sync")
    title.trigger("blur")
    await settle()

    assert "Weekly sync" in _labels(user)


async def test_transcribing_shows_the_queued_job_at_once(hanging_env: Env) -> None:
    env = hanging_env
    info = _add_run(env, 1, audio=100)
    await _select(env, info.id)

    env.user.find(marker=f"transcribe:{info.id}").click()
    await settle()

    assert _has(env.user, f"abort:{info.id}")
    env.user.find(marker=f"abort:{info.id}").click()
    await settle()
    await _until(
        lambda: (s := env.jobs.status(info.id)) is not None and s.state is JobState.CANCELLED
    )


async def test_an_imported_file_is_listed_and_selected_at_once(env: Env, tmp_path: Path) -> None:
    user = env.user
    old = _add_run(env, 1)
    await _select(env, old.id)
    source = tmp_path / "Besprechung.flac"
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    env.dialogs.audio = source

    await env.page.add_file()
    await settle()

    imported = next(run.id for run in env.store.list_runs() if run.id != old.id)
    assert _shown(user, imported)
    assert _has(user, f"title:{imported}")
    assert not _has(user, f"title:{old.id}")
    await _until(lambda: (s := env.jobs.status(imported)) is not None and s.state.name == "DONE")


async def test_a_recorder_error_is_notified_once_until_it_changes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    status = [RecorderStatus(state=RecorderState.IDLE)]
    monkeypatch.setattr(env.controller, "recorder_status", lambda: status[0])

    assert user.client
    client = user.client

    async def tick_with(error: str | None) -> None:
        status[0] = RecorderStatus(state=RecorderState.IDLE, error=error)
        with client:
            await env.page.tick()

    def notified(error: str) -> int:
        return sum(error in message for message in user.notify.messages)

    await tick_with("Disk A is full")
    await tick_with("Disk A is full")
    await tick_with("Disk A is full")
    assert notified("Disk A is full") == 1

    await tick_with("Disk B is full")
    await tick_with("Disk B is full")
    assert (notified("Disk A is full"), notified("Disk B is full")) == (1, 1)

    await tick_with(None)
    await tick_with("Disk A is full")
    assert notified("Disk A is full") == 2


async def test_a_summary_shows_loading_and_a_refused_second_press_keeps_it(env: Env) -> None:
    user = env.user
    run_id = await _transcribed_recording(env)
    slow = _SlowSummarizer()
    env.controller._s = replace(env.controller._s, summarizer=slow)

    def loading() -> bool:
        return bool(_element(user, f"summarize:{run_id}", ui.button).props.get("loading"))

    assert not loading()
    first = asyncio.create_task(env.page.summarize(run_id))
    await _poll(slow.started.is_set, deadline_s=10)
    assert loading()

    await env.page.summarize(run_id)  # refused: one summary is running already
    await settle()

    assert loading()
    slow.release.set()
    await first
    await settle()
    assert not loading()


async def test_a_failed_summary_ends_the_loading_state(env: Env) -> None:
    user = env.user
    run_id = await _transcribed_recording(env)
    env.summarizer.error = "Not logged in"

    await env.page.summarize(run_id)
    await settle()

    assert user.notify.contains("Not logged in")
    button = _element(user, f"summarize:{run_id}", ui.button)
    assert not button.props.get("loading")


# A title being typed, and what a refresh may redraw ---------------------------------------------


async def _editing(env: Env, text: str) -> tuple[ui.input, RunInfo]:
    """Select a transcribed recording and type `text` into its title, without leaving the field."""
    info = _add_run(env, 1, transcript=_transcript(), status=_done())
    await _select(env, info.id)
    field = _element(env.user, f"title:{info.id}", ui.input)
    env.user.find(marker=f"title:{info.id}").trigger("focus").type(text)
    return field, info


async def test_a_title_being_typed_survives_the_refresh_a_job_change_causes(env: Env) -> None:
    user = env.user
    field, info = await _editing(env, "Weekly sy")
    env.controller.summarize(info.id)  # a summary arrives, and names the recording
    other = _add_run(env, 2, status=_done())  # a job changes: the next tick redraws the page

    await _until(lambda: _shown(user, other.id), deadline_s=10)
    await _until(lambda: _has(user, f"summary:{info.id}"), deadline_s=10)

    assert _element(user, f"title:{info.id}", ui.input) is field
    assert field.value == "Weekly sy"


async def test_a_focused_title_is_not_rebuilt_by_a_refresh(env: Env) -> None:
    info = _add_run(env, 1)
    await _select(env, info.id)
    field = _element(env.user, f"title:{info.id}", ui.input)
    env.user.find(marker=f"title:{info.id}").trigger("focus")

    await env.page.refresh_runs()
    await settle()

    assert _element(env.user, f"title:{info.id}", ui.input) is field


async def test_a_title_that_is_not_being_edited_follows_the_saved_one(env: Env) -> None:
    info = _add_run(env, 1, transcript=_transcript(), status=_done())
    await _select(env, info.id)
    field = _element(env.user, f"title:{info.id}", ui.input)
    env.controller.summarize(info.id)  # the summary names the untitled recording

    await env.page.refresh_runs()
    await settle()

    renamed = _element(env.user, f"title:{info.id}", ui.input)
    assert renamed is not field
    assert renamed.value == "Plan für Q1"


async def test_leaving_the_title_field_unchanged_saves_and_redraws_nothing(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = _add_run(env, 1, notes=RunNotes(title="Budget review"))
    await _select(env, info.id)
    saved: list[str] = []
    monkeypatch.setattr(env.controller, "set_title", lambda _id, title: saved.append(title))
    field = _element(env.user, f"title:{info.id}", ui.input)
    row = _element(env.user, f"run:{info.id}", ui.element)

    env.user.find(marker=f"title:{info.id}").trigger("focus").trigger("blur")
    await settle()

    assert saved == []
    assert _element(env.user, f"title:{info.id}", ui.input) is field
    assert _element(env.user, f"run:{info.id}", ui.element) is row


async def test_a_changed_title_is_saved_once_however_often_the_field_is_left(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    field, info = await _editing(env, "Weekly sync")
    saved: list[str] = []
    set_title = env.controller.set_title

    def record(run_id: str, title: str) -> None:
        saved.append(title)
        set_title(run_id, title)

    monkeypatch.setattr(env.controller, "set_title", record)

    env.user.find(marker=f"title:{info.id}").trigger("blur").trigger("blur")
    await settle()

    assert saved == ["Weekly sync"]
    assert env.store.load_notes(info.id).title == "Weekly sync"
    assert field.value == "Weekly sync"


async def test_blanks_around_the_saved_title_are_no_change(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = _add_run(env, 1, notes=RunNotes(title="Budget review"))
    await _select(env, info.id)
    saved: list[str] = []
    monkeypatch.setattr(env.controller, "set_title", lambda _id, title: saved.append(title))
    field = _element(env.user, f"title:{info.id}", ui.input)

    env.user.find(marker=f"title:{info.id}").trigger("focus").type("   ").trigger("blur")
    await settle()

    assert saved == []
    assert field.value == "Budget review"  # shown as saved


async def test_a_title_that_cannot_be_saved_is_explained_and_the_saved_one_is_shown(
    env: Env,
) -> None:
    field, info = await _editing(env, "x" * 201)

    env.user.find(marker=f"title:{info.id}").trigger("blur")
    await settle()

    assert env.user.notify.contains("at most 200 characters")
    assert field.value == ""
    assert env.store.load_notes(info.id).title is None


async def test_what_is_typed_in_the_title_is_saved_before_another_recording_is_shown(
    env: Env,
) -> None:
    field, info = await _editing(env, "Weekly sync")
    other = _add_run(env, 2)
    await env.page.refresh_runs()
    await settle()

    env.page.select(other.id)  # e.g. an import finishing while the title is being typed
    await settle()

    assert field.value == "Weekly sync"
    assert env.store.load_notes(info.id).title == "Weekly sync"
    assert _has(env.user, f"title:{other.id}")


# Selecting leaves the list alone ----------------------------------------------------------------


async def test_selecting_a_recording_does_not_rebuild_or_reread_the_list(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    ids = _old_runs(env, 5)
    await user.open("/")
    rows = {run_id: _element(user, f"run:{run_id}", ui.element) for run_id in ids}
    listed: list[None] = []
    runs = env.controller.runs

    def counted() -> list[RunView]:
        listed.append(None)
        return runs()

    monkeypatch.setattr(env.controller, "runs", counted)

    user.find(marker=f"run:{ids[0]}").click()
    await settle()

    assert all(_element(user, f"run:{run_id}", ui.element) is rows[run_id] for run_id in ids)
    assert listed == []
    selected = [run_id for run_id, row in rows.items() if "selected" in row.classes]
    assert selected == [ids[0]]
    assert {run_id: row.props["aria-current"] for run_id, row in rows.items()} == {
        run_id: str(run_id == ids[0]).lower() for run_id in ids
    }
    assert _has(user, f"title:{ids[0]}")


async def test_searching_keeps_the_search_field_and_its_focus(env: Env) -> None:
    _old_runs(env, 2)
    env.user.find(marker="refresh-runs").click()
    await settle()
    field = _element(env.user, "search", ui.input)

    env.user.find(marker="search").type("zzz")
    await _until(lambda: NO_MATCH in _labels(env.user), deadline_s=5)

    assert _element(env.user, "search", ui.input) is field


async def test_the_folder_is_read_once_at_start_and_off_the_event_loop(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_thread = threading.get_ident()
    readers: list[int] = []
    runs = env.controller.runs

    def counted() -> list[RunView]:
        readers.append(threading.get_ident())
        return runs()

    monkeypatch.setattr(env.controller, "runs", counted)

    await env.user.open("/")
    for _ in range(3):  # the page's own ticks have nothing new to show
        await env.page.tick()
    await settle()
    assert len(readers) == 1

    env.user.find(marker="refresh-runs").click()
    await settle()
    assert len(readers) == 2
    assert loop_thread not in readers


# Saving a recording that cannot be transcribed yet ----------------------------------------------


async def test_a_recording_is_shown_as_saved_when_it_cannot_be_transcribed(
    env_without_token: Env,
) -> None:
    env = env_without_token
    user = env.user
    other = _add_run(env, 1)
    run_id = await _start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.page.select(other.id)  # looking at an older recording meanwhile

    user.find(marker="stop").click()
    await settle()

    assert user.notify.contains("The audio is saved but was not transcribed.")
    assert user.notify.contains("Hugging Face token")
    assert user.notify.contains("Then press Transcribe.")
    assert _has(user, f"title:{run_id}")  # shown, not the older recording
    assert "selected" in _element(user, f"run:{run_id}", ui.element).classes
    assert _element(user, f"status:{run_id}", ui.badge).text == "Recorded"
    assert env.jobs.status(run_id) is None


async def test_an_imported_file_is_shown_as_saved_when_it_cannot_be_transcribed(
    env_without_token: Env, tmp_path: Path
) -> None:
    env = env_without_token
    old = _add_run(env, 1)
    await _select(env, old.id)
    source = tmp_path / "Besprechung.flac"
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    env.dialogs.audio = source

    await env.page.add_file()
    await settle()

    imported = next(run.id for run in env.store.list_runs() if run.id != old.id)
    assert env.user.notify.contains("Added Besprechung.flac. The audio is saved but")
    assert env.user.notify.contains("Hugging Face token")
    assert _has(env.user, f"title:{imported}")
    assert "selected" in _element(env.user, f"run:{imported}", ui.element).classes


async def test_a_blank_worker_url_is_explained_when_a_recording_is_saved(env: Env) -> None:
    remote = env.controller.transcription.model_copy(update={"backend": "remote"})
    env.controller._save(env.controller.settings.model_copy(update={"transcription": remote}))
    run_id = await _start_recording(env)

    env.user.find(marker="stop").click()
    await settle()

    assert env.user.notify.contains("Enter the worker's URL under Settings")
    assert _has(env.user, f"title:{run_id}")


def _record_dismissal(dismissed: list[ui.element]) -> Callable[[ui.element], None]:
    def dismiss(notification: ui.element) -> None:
        dismissed.append(notification)

    return dismiss


class _SlowImport:
    """Holds an import until released, like a file that takes a while to convert."""

    def __init__(self, controller: AppController) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self._import = controller.import_file

    def __call__(self, source: Path) -> Saved:
        self.started.set()
        assert self.release.wait(timeout=10)
        return self._import(source)


def _flac(folder: Path, name: str) -> Path:
    source = folder / name
    sf.write(source, np.zeros(16_000, dtype=np.float32), 16_000, format="FLAC")
    return source


async def test_adding_a_large_file_shows_progress_and_then_says_it_was_added(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow = _SlowImport(env.controller)
    monkeypatch.setattr(env.controller, "import_file", slow)
    dismissed: list[ui.element] = []
    monkeypatch.setattr(ui.notification, "dismiss", _record_dismissal(dismissed))
    env.dialogs.audio = _flac(tmp_path, "Besprechung.flac")

    adding = asyncio.create_task(env.page.add_file())
    await _poll(slow.started.is_set, deadline_s=10)

    [progress] = env.user.find(kind=ui.notification).elements
    assert isinstance(progress, ui.notification)
    assert progress.message == "Adding Besprechung.flac ..."
    assert progress.spinner
    assert progress.timeout == 0  # it stays until the file is added
    assert dismissed == []
    slow.release.set()
    await adding

    assert dismissed == [progress]
    assert env.user.notify.contains("Added Besprechung.flac.")
    assert not env.user.notify.contains("saved but")


async def test_a_file_that_cannot_be_added_ends_its_progress_notice(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dismissed: list[ui.element] = []
    monkeypatch.setattr(ui.notification, "dismiss", _record_dismissal(dismissed))
    broken = tmp_path / "kaputt.flac"
    broken.write_bytes(b"not audio")
    env.dialogs.audio = broken

    await env.page.add_file()

    assert len(dismissed) == 1
    assert not env.user.notify.contains("Added kaputt.flac")


# The remote worker settings ---------------------------------------------------------------------


async def _choose_remote(env: Env) -> None:
    await _open_settings(env)
    env.user.find(marker="backend").click()
    env.user.find("Remote worker").click()
    await settle()


async def test_choosing_the_remote_worker_saves_nothing_until_its_url_is_saved(env: Env) -> None:
    await _choose_remote(env)

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url) == ("local", "")
    assert _element(env.user, "backend", ui.select).value == "remote"
    assert "Enter the worker's URL and press Save to transcribe on the worker." in _labels(env.user)


async def test_saving_the_worker_without_a_url_is_refused_with_a_message(env: Env) -> None:
    await _choose_remote(env)

    env.user.find(marker="remote-save").click()
    await settle()

    assert env.user.notify.contains("Enter the worker's URL")
    assert env.settings_store.load().transcription.backend == "local"


async def test_saving_the_worker_says_so_and_switches_to_it(env: Env) -> None:
    await env.user.should_see(marker="model-download")
    await _choose_remote(env)
    env.user.find(marker="remote-url").type("http://gpu-box:41738")
    env.user.find(marker="remote-token").type("abc")

    env.user.find(marker="remote-save").click()
    await settle()

    assert env.user.notify.contains("Remote worker saved.")
    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url, saved.remote_token) == (
        "remote",
        "http://gpu-box:41738",
        "abc",
    )
    assert "Enter the worker's URL and press Save to transcribe on the worker." not in _labels(
        env.user
    )
    await env.user.should_not_see(marker="model-download")  # nothing is downloaded on this PC


async def test_worker_edits_are_kept_and_closing_the_settings_warns_about_them(env: Env) -> None:
    await _choose_remote(env)
    env.user.find(marker="remote-url").type("http://gpu-box:41738")
    env.user.find(marker="remote-token").type("abc")

    env.user.find(marker="settings-close").click()
    await settle()

    assert env.user.notify.contains("not saved yet")
    await _open_settings(env)
    assert _element(env.user, "remote-url", ui.input).value == "http://gpu-box:41738"
    assert _element(env.user, "remote-token", ui.input).value == "abc"
    assert env.settings_store.load().transcription.remote_url == ""


async def test_closing_the_settings_without_worker_edits_does_not_warn(env: Env) -> None:
    await _open_settings(env)
    env.user.find(marker="settings-close").click()
    await settle()
    await _choose_remote(env)
    env.user.find(marker="remote-url").type("http://gpu-box:41738")
    env.user.find(marker="remote-save").click()
    await settle()

    env.user.find(marker="settings-close").click()
    await settle()

    assert not env.user.notify.contains("not saved yet")


async def test_choosing_this_pc_again_drops_the_unsaved_choice_of_the_worker(env: Env) -> None:
    await _choose_remote(env)

    env.user.find(marker="backend").click()
    env.user.find("This PC").click()
    await settle()

    assert not _has(env.user, "remote-url")
    assert _element(env.user, "backend", ui.select).value == "local"
    env.user.find(marker="settings-close").click()
    await settle()
    assert not env.user.notify.contains("not saved yet")


async def test_a_stored_remote_choice_without_a_url_cannot_be_saved_blank(env: Env) -> None:
    remote = env.controller.transcription.model_copy(update={"backend": "remote"})
    env.controller._save(env.controller.settings.model_copy(update={"transcription": remote}))
    await _open_settings(env)

    env.user.find(marker="remote-save").click()
    await settle()

    assert _element(env.user, "remote-url", ui.input).value == ""
    assert env.user.notify.contains("Enter the worker's URL")


async def test_no_download_is_announced_for_a_remote_worker(env: Env) -> None:
    await env.user.should_see(marker="model-download")
    env.controller.set_remote("http://gpu-box:41738", "")

    env.user.find(marker="refresh-runs").click()
    await settle()

    await env.user.should_not_see(marker="model-download")


# The audio devices ------------------------------------------------------------------------------


async def test_devices_that_cannot_be_listed_at_start_are_shown_in_the_window(env: Env) -> None:
    env.backend.list_error = OSError("sound server is down")
    with pytest.raises(OSError, match="sound server"):
        env.controller.refresh_devices()

    await env.user.open("/")

    assert env.user.notify.contains("The audio devices could not be listed: sound server is down")
    [problem] = env.user.find(marker="device-error").elements
    assert isinstance(problem, ui.label)
    assert problem.text == "The audio devices could not be listed: sound server is down"


async def test_a_device_problem_goes_when_the_devices_can_be_listed_again(env: Env) -> None:
    env.backend.list_error = OSError("sound server is down")
    env.user.find(marker="refresh-devices").click()
    await _until(lambda: _has(env.user, "device-error"), deadline_s=10)
    env.backend.list_error = None

    env.user.find(marker="refresh-devices").click()

    await _until(lambda: not _has(env.user, "device-error"), deadline_s=10)
    await env.user.should_see("Mic A")


async def test_the_last_recording_device_cannot_be_unticked(env: Env) -> None:
    user = env.user
    await _start_recording(env)

    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    await user.should_see("Stop recording 'Mic A'?")
    user.find(marker="confirm").click()
    await settle()

    assert user.notify.contains(
        "A recording needs at least one device. Stop the recording instead."
    )
    assert env.controller.recorder_status().devices == {MIC.id}
    assert "check_box" in _icon_names(user, device_marker(MIC.id))  # still ticked
    user.find(marker="stop").click()
    await settle()


# Keyboard and screen readers --------------------------------------------------------------------


async def test_recordings_and_devices_are_focusable_controls_with_a_role(env: Env) -> None:
    info = _add_run(env, 1)
    await _select(env, info.id)
    run_row = _element(env.user, f"run:{info.id}", ui.element)
    mic_row = _element(env.user, device_marker(MIC.id), ui.element)

    assert (run_row.props["role"], str(run_row.props["tabindex"])) == ("button", "0")
    assert (mic_row.props["role"], str(mic_row.props["tabindex"])) == ("checkbox", "0")
    assert mic_row.props["aria-checked"] == "false"
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    assert _element(env.user, device_marker(MIC.id), ui.element).props["aria-checked"] == "true"


@pytest.mark.parametrize("key", ["keydown.enter", "keydown.space.prevent"])
async def test_a_recording_is_selected_with_the_keyboard(env: Env, key: str) -> None:
    older, newer = _old_runs(env, 2)
    await env.user.open("/")
    assert _has(env.user, f"title:{newer}")

    env.user.find(marker=f"run:{older}").trigger(key)
    await settle()

    assert _has(env.user, f"title:{older}")
    assert "selected" in _element(env.user, f"run:{older}", ui.element).classes


@pytest.mark.parametrize("key", ["keydown.enter", "keydown.space.prevent"])
async def test_a_device_is_ticked_with_the_keyboard_and_keeps_the_focus(
    env: Env, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    focused: list[ui.element] = []

    def record(self: ui.element, name: str, *args: object, **kwargs: object) -> None:
        del args, kwargs
        if name == "focus":
            focused.append(self)

    monkeypatch.setattr(ui.element, "run_method", record)
    runs = env.controller.runs

    def slow_disk() -> list[RunView]:
        time.sleep(0.3)  # the page reads the folder after the toggle, then moves the focus
        return runs()

    monkeypatch.setattr(env.controller, "runs", slow_disk)

    env.user.find(marker=device_marker(MIC.id)).trigger(key)
    await settle()

    assert env.controller.selected == {MIC.id}
    assert focused == [_element(env.user, device_marker(MIC.id), ui.element)]  # the rebuilt row


async def test_a_device_that_is_gone_is_explained_without_moving_the_focus(env: Env) -> None:
    await env.page.toggle("input:Unplugged")

    assert env.user.notify.contains("no longer available")


async def test_every_icon_only_control_and_every_field_has_a_name(
    env_without_token: Env,
) -> None:
    env = env_without_token
    summary = Summary(markdown="## Summary\n\nText", model="haiku", created=NOW)
    info = _add_run(env, 1, transcript=_transcript(), notes=RunNotes(summary=summary))
    await _select(env, info.id)
    await _choose_remote(env)
    buttons = [b for b in env.user.find(kind=ui.button).elements if not b.text]
    fields = env.user.find(kind=ui.input).elements

    assert len(buttons) >= 8
    assert [b.props["icon"] for b in buttons if not b.props.get("aria-label")] == []
    assert len(fields) >= 5
    unnamed = [f for f in fields if not (f.props.get("label") or f.props.get("aria-label"))]
    assert unnamed == []


# What else the window shows ---------------------------------------------------------------------


async def test_a_single_word_and_a_single_speaker_are_not_plural(env: Env) -> None:
    one = Transcript(
        utterances=(Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo"),),
        model="m",
        language="de",
    )
    info = _add_run(env, 1, transcript=one, status=_done())

    await _select(env, info.id)

    assert {"1 word", "1 speaker"} <= set(_labels(env.user))


async def test_the_audio_size_is_not_shown_while_it_is_still_growing(env: Env) -> None:
    user = env.user
    run_id = await _start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    await env.page.refresh_runs()
    assert _has(user, f"title:{run_id}")
    assert not [label for label in _labels(user) if SIZE_LABEL.fullmatch(label)]

    user.find(marker="stop").click()
    await settle()

    await _until(lambda: any(SIZE_LABEL.fullmatch(label) for label in _labels(user)), 10)


async def test_an_unreadable_recording_can_be_deleted(env: Env) -> None:
    user = env.user
    run_id, path = env.store.create_run_dir(NOW)
    (path / INFO_FILE).write_text("{broken", encoding="utf-8")
    await _select(env, run_id)

    user.find(marker=f"delete:{run_id}").click()
    await settle()
    await user.should_see("with its audio and transcript")
    assert not _has(user, f"transcribe:{run_id}")  # nothing else can be done with it
    user.find(marker="confirm").click()
    await settle()

    assert not path.exists()
    await user.should_not_see(marker=f"run:{run_id}")


async def test_a_summary_card_is_labelled_notes_because_the_summary_brings_its_own_heading(
    env: Env,
) -> None:
    summary = Summary(markdown="## Summary\n\nÜbersicht.", model="haiku", created=NOW)
    info = _add_run(env, 1, transcript=_transcript(), notes=RunNotes(summary=summary))

    await _select(env, info.id)

    assert "Notes" in _labels(env.user)
    assert "Summary" not in _labels(env.user)
    assert [e.content for e in env.user.find(kind=ui.markdown).elements] == [summary.markdown]


async def test_a_summary_is_not_paid_for_when_the_notes_file_cannot_be_read(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    (env.store.run_dir(run_id) / "notes.json").write_text("{broken", encoding="utf-8")

    env.user.find(marker=f"summarize:{run_id}").click()

    await _until(lambda: env.user.notify.contains("notes.json"), deadline_s=10)
    assert env.summarizer.calls == []
    assert not env.user.notify.contains("validation")


async def test_a_vanished_transcript_is_reported_once(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    (env.store.run_dir(run_id) / "transcript.json").unlink()

    env.user.find(marker=f"copy:{run_id}").click()
    await settle()

    shown = [m for m in env.user.notify.messages if "missing or unreadable" in m]
    assert len(shown) == 1


async def test_a_job_cut_off_by_closing_the_window_says_so_and_can_be_started_again(
    env: Env,
) -> None:
    running = JobStatus(state=JobState.RUNNING, stage="Transcribing", progress=0.4)
    info = _add_run(env, 1, audio=100, status=running)  # loaded as after a restart

    await _select(env, info.id)

    assert "PyScribe was closed before this job finished. Start it again." in _labels(env.user)
    assert _element(env.user, f"status:{info.id}", ui.badge).text == "Failed"
    assert _has(env.user, f"transcribe:{info.id}")


async def test_an_older_folder_read_does_not_replace_a_newer_one(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()
    reads: list[None] = []
    runs = env.controller.runs

    def gated() -> list[RunView]:
        first = not reads
        reads.append(None)
        listed = runs()  # what the folder holds at the time of the read
        if first:
            started.set()
            assert release.wait(timeout=10)
        return listed

    monkeypatch.setattr(env.controller, "runs", gated)
    older = asyncio.create_task(env.page.refresh_runs())
    await _poll(started.is_set, deadline_s=10)
    [run_id] = _old_runs(env, 1)  # arrives after the first read began

    await env.page.refresh_runs()
    release.set()
    await older
    await settle()

    assert _shown(env.user, run_id)


async def test_a_recording_that_cannot_be_stopped_is_reported_and_keeps_running(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await _start_recording(env)
    other = _add_run(env, 1)
    env.page.select(other.id)

    def disk_gone() -> Saved:
        msg = "The disk is gone"
        raise OSError(msg)

    monkeypatch.setattr(env.controller, "stop_recording", disk_gone)
    env.user.find(marker="stop").click()
    await settle()

    assert env.user.notify.contains("The disk is gone")
    assert env.controller.recorder_status().run_id == run_id
    assert _has(env.user, f"title:{other.id}")  # nothing was saved, so nothing is shown as saved
    monkeypatch.undo()
    env.user.find(marker="stop").click()
    await settle()


async def test_why_a_device_stays_lost_is_said_once(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    reason = "Example Mic now runs at 44100 Hz, not the 48000 Hz of its track."
    status = [RecorderStatus(state=RecorderState.IDLE)]
    monkeypatch.setattr(env.controller, "recorder_status", lambda: status[0])
    assert user.client
    client = user.client

    async def tick_with(reasons: dict[str, str]) -> None:
        status[0] = RecorderStatus(
            state=RecorderState.RECORDING,
            run_id="2026-11-26_09-30-00",
            devices=frozenset({MIC.id}),
            lost=frozenset({MIC.id}),
            lost_reasons=reasons,
        )
        with client:
            await env.page.tick()

    await tick_with({})
    await tick_with({MIC.id: reason})
    assert sum(reason in message for message in user.notify.messages) == 1
    await tick_with({MIC.id: reason})

    assert sum(reason in message for message in user.notify.messages) == 1


async def test_themed_buttons_carry_no_quasar_colour_that_would_override_the_theme(
    env: Env,
) -> None:
    run_id = await _transcribed_recording(env)

    for marker, colour in (
        (f"delete:{run_id}", "ps-error"),
        (f"delete-audio:{run_id}", "ps-muted"),
    ):
        button = _element(env.user, marker, ui.button)
        assert colour in button.classes
        assert not any(c.startswith(("bg-", "text-")) for c in button.classes), marker


# Mutation survivors: what a user sees after settings, titles and listings change ----------------


def _hint(user: User, marker: str) -> str:
    target = f"#{_element(user, marker, ui.button).html_id}"
    [tooltip] = [
        element
        for element in user.find(kind=ui.tooltip).elements
        if element.props["target"] == target
    ]
    return str(tooltip.text)


async def _titled_and_shown(env: Env) -> tuple[ui.input, RunInfo]:
    info = _add_run(env, 1, notes=RunNotes(title="Budget review"))
    await _select(env, info.id)
    return _element(env.user, f"title:{info.id}", ui.input), info


async def test_a_title_that_was_not_touched_follows_the_one_saved_elsewhere(env: Env) -> None:
    field, info = await _titled_and_shown(env)
    env.controller.set_title(info.id, "Renamed elsewhere")

    await env.page.refresh_runs()
    await settle()

    renamed = _element(env.user, f"title:{info.id}", ui.input)
    assert renamed is not field
    assert renamed.value == "Renamed elsewhere"


async def test_a_title_field_that_was_left_follows_the_one_saved_elsewhere(env: Env) -> None:
    field, info = await _titled_and_shown(env)
    env.user.find(marker=f"title:{info.id}").trigger("focus").trigger("blur")
    env.controller.set_title(info.id, "Renamed elsewhere")

    await env.page.refresh_runs()
    await settle()

    renamed = _element(env.user, f"title:{info.id}", ui.input)
    assert renamed is not field
    assert renamed.value == "Renamed elsewhere"


async def test_a_title_typed_for_an_unreadable_recording_is_not_saved_onto_it_later(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    field, info = await _titled_and_shown(env)
    other = _add_run(env, 2)
    env.user.find(marker=f"title:{info.id}").trigger("focus").type(" and more")
    run = env.controller.run

    def unreadable(_run_id: str | None) -> RunView:
        msg = "folder unreadable"
        raise OSError(msg)

    monkeypatch.setattr(env.controller, "run", unreadable)
    await env.page.refresh_runs()
    await settle()
    monkeypatch.setattr(env.controller, "run", run)

    await env.page.refresh_runs()
    env.user.find(marker=f"run:{other.id}").click()
    await settle()

    assert field.value != ""
    assert env.store.load_notes(info.id).title == "Budget review"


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
    monkeypatch.setattr(env.controller, "recorder_status", lambda: status)
    await env.user.open("/")
    assert env.user.client
    page = env.page

    with env.user.client:
        await page.tick()

    assert env.user.notify.contains(reason)


async def test_a_job_that_already_ran_does_not_rebuild_the_list_on_the_first_look(
    env: Env,
) -> None:
    info = _add_run(env, 1, status=_done())
    await env.user.open("/")
    assert env.user.client
    row = _element(env.user, f"run:{info.id}", ui.element)

    with env.user.client:
        await env.page.tick()
    await settle()

    assert _element(env.user, f"run:{info.id}", ui.element) is row


async def test_a_folder_that_cannot_be_listed_says_so_in_the_list(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable() -> None:
        msg = "folder unreadable"
        raise OSError(msg)

    monkeypatch.setattr(env.controller, "runs", unreadable)

    env.user.find(marker="refresh-runs").click()
    await settle()

    await env.user.should_see("The recordings could not be listed. Check the folder")


async def test_the_folder_can_only_be_changed_while_nothing_is_recorded(env: Env) -> None:
    assert _enabled(env.user, "browse")

    await _start_recording(env)
    assert not _enabled(env.user, "browse")

    env.user.find(marker="stop").click()
    await settle()
    assert _enabled(env.user, "browse")


async def test_closing_the_settings_warns_when_the_worker_was_chosen_but_not_saved(
    env: Env,
) -> None:
    await _choose_remote(env)

    env.user.find(marker="settings-close").click()
    await settle()

    assert env.user.notify.contains("not saved yet")


async def _saved_worker(env: Env) -> None:
    env.controller.set_remote("http://gpu-box:41738", "abc")
    env.user.find(marker="refresh-runs").click()
    await _open_settings(env)


async def test_a_changed_worker_url_is_warned_about_even_with_the_worker_chosen(env: Env) -> None:
    await _saved_worker(env)
    env.user.find(marker="remote-url").type("9")

    env.user.find(marker="settings-close").click()
    await settle()

    assert env.user.notify.contains("not saved yet")


async def test_a_worker_url_typed_back_to_the_saved_one_is_not_warned_about(env: Env) -> None:
    await _saved_worker(env)
    url = _element(env.user, "remote-url", ui.input)
    env.user.find(marker="remote-url").type("9")
    url.set_value("http://gpu-box:41738")

    env.user.find(marker="settings-close").click()
    await settle()

    assert not env.user.notify.contains("not saved yet")


async def test_a_worker_url_typed_with_blanks_is_no_unsaved_edit_once_saved(env: Env) -> None:
    await _choose_remote(env)
    env.user.find(marker="remote-url").type(" http://gpu-box:41738 ")
    env.user.find(marker="remote-save").click()
    await settle()

    env.user.find(marker="settings-close").click()
    await settle()

    assert not env.user.notify.contains("not saved yet")


async def test_saving_a_worker_removes_the_setup_warning_about_the_local_token(
    env_without_token: Env,
) -> None:
    user = env_without_token.user
    await user.should_see(marker="setup-needed")
    await _choose_remote(env_without_token)
    user.find(marker="remote-url").type("http://gpu-box:41738")

    user.find(marker="remote-save").click()
    await settle()

    await user.should_not_see(marker="setup-needed")


async def test_a_settings_change_leaves_the_other_settings_controls_as_they_are(env: Env) -> None:
    await _open_settings(env)
    switch = _element(env.user, "auto-transcribe", ui.switch)

    env.user.find(marker="diarize").click()
    await settle()

    assert _element(env.user, "auto-transcribe", ui.switch) is switch


async def test_the_summarize_hint_names_the_claude_model_chosen_in_the_settings(env: Env) -> None:
    info = _add_run(env, 1, transcript=_transcript(), status=_done())
    await _select(env, info.id)
    await _open_settings(env)

    _element(env.user, "summary-model", ui.select).set_value("sonnet")
    await settle()

    assert env.controller.summary_model == "sonnet"
    assert "Sonnet" in _hint(env.user, f"summarize:{info.id}")


def _button(env: Env, marker: str) -> ui.button:
    button = env.user.find(marker=marker).elements.pop()
    assert isinstance(button, ui.button)
    return button


async def test_pressing_record_does_not_freeze_the_window_while_devices_open(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    release = threading.Event()
    env.backend.slow_open = release
    env.user.find(marker="start").click()

    await _poll(env.backend.opening.is_set, deadline_s=5)  # the loop ran on while the open waits

    assert not _button(env, "start").enabled
    assert not _button(env, "stop").enabled
    release.set()
    await settle()
    assert env.controller.recorder_status().state is RecorderState.RECORDING
    assert _button(env, "stop").enabled
    env.user.find(marker="stop").click()
    await settle()


async def test_pressing_stop_twice_saves_once_without_an_error(env: Env) -> None:
    await _start_recording(env)

    stop = env.user.find(marker="stop")
    stop.click()
    stop.click()
    await settle()

    assert env.controller.recorder_status().state is RecorderState.IDLE
    assert not env.user.notify.contains("No recording")


async def test_the_buttons_keep_their_elements_so_keyboard_focus_survives(env: Env) -> None:
    await env.user.should_see("Record")
    stop_before = _button(env, "stop").id

    await _start_recording(env)

    assert _button(env, "stop").id == stop_before
    env.user.find(marker="stop").click()
    await settle()


async def test_the_devices_stay_beside_the_recording_in_a_half_screen_window(env: Env) -> None:
    half_screen_px = 960
    right, left = int(env.page.right.props["breakpoint"]), int(env.page.left.props["breakpoint"])
    assert right < half_screen_px
    assert left > right
    assert env.page.clock.visible  # the recording state stays in the header at any width


async def test_a_rename_made_in_another_window_shows_up_here(env: Env) -> None:
    run_id = await _transcribed_recording(env)

    env.controller.set_title(run_id, "Budget Q1")  # what another window does
    await settle()

    await env.user.should_see("Budget Q1")


async def test_a_recording_deleted_in_another_window_leaves_the_list_here(env: Env) -> None:
    first, second = _old_runs(env, 2)
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{second}").click()
    await settle()

    env.controller.delete_run(second)
    await settle()

    await env.user.should_not_see(marker=f"run:{second}")
    await env.user.should_see(marker=f"title:{first}")


async def test_deleting_the_shown_recording_shows_the_next_older_one(env: Env) -> None:
    oldest, middle, newest = _old_runs(env, 3)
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
    assert env.page.selected == oldest
    assert newest != oldest


async def test_deleting_the_oldest_shown_recording_shows_the_newer_one(env: Env) -> None:
    oldest, newest = _old_runs(env, 2)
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


async def test_a_change_elsewhere_does_not_redraw_the_shown_recording(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    shown = env.user.find(marker=f"text:{run_id}").elements.pop().id

    await env.page.refresh_runs()  # what any job or recorder change of another recording causes
    await settle()

    assert env.user.find(marker=f"text:{run_id}").elements.pop().id == shown


def _all_buttons(env: Env) -> list[ui.button]:
    return [e for e in env.page.client.elements.values() if isinstance(e, ui.button)]


async def test_every_button_text_is_written_as_typed_not_in_capitals(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle()
    env.controller.set_remote("http://worker.example.com:41738", "")
    env.page.settings.refresh()
    await settle()

    buttons = _all_buttons(env)

    assert len(buttons) > 8
    for button in buttons:
        if button.text:
            assert "no-caps" in button.props, button.text


async def test_the_settings_help_names_the_command_without_markup(env: Env) -> None:
    env.user.find(marker="settings").click()

    await env.user.should_see("the 'claude' command")
    await env.user.should_not_see("`")


async def test_the_two_tokens_are_told_apart(env_without_token: Env) -> None:
    env = env_without_token
    env.user.find(marker="settings").click()
    await settle()
    token = env.user.find(marker="hf-token").elements.pop()
    assert token.props["label"] == "Hugging Face token"

    env.controller.set_remote("http://worker.example.com:41738", "")
    env.page.settings.refresh()
    await settle()

    assert env.user.find(marker="remote-token").elements.pop().props["label"] == "Worker token"


async def test_a_title_cannot_be_typed_beyond_the_limit(env: Env) -> None:
    run_id = await _transcribed_recording(env)

    field = env.user.find(marker=f"title:{run_id}").elements.pop()

    assert int(field.props["maxlength"]) == TITLE_MAX


async def test_markdown_is_offered_only_when_there_is_something_to_copy(env: Env) -> None:
    [run_id] = _old_runs(env, 1)
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{run_id}").click()
    await settle()
    await env.user.should_see(marker=f"delete:{run_id}")

    await env.user.should_not_see(marker=f"copy-md:{run_id}")

    env.store.save_notes(
        run_id, RunNotes(summary=Summary(markdown="M", model="sonnet", created=NOW))
    )
    env.user.find(marker="refresh-runs").click()
    await settle()
    await env.user.should_see(marker=f"copy-md:{run_id}")


async def test_the_level_meters_are_not_red_while_recording(env: Env) -> None:
    await _start_recording(env)

    meter = env.user.find(marker="level-" + device_marker(MIC.id)).elements.pop()

    assert "negative" not in str(meter.props["color"])
    env.user.find(marker="stop").click()
    await settle()


async def test_the_folder_is_shown_with_its_slashes_in_place(env: Env) -> None:
    label = env.user.find(marker="save-dir").elements.pop()
    assert isinstance(label, ui.label)

    assert label.text == "‎" + str(env.controller.save_dir) + "‎"


async def test_the_devices_list_keeps_a_device_the_recording_still_holds(env: Env) -> None:
    await _start_recording(env)
    env.backend.devices.remove(MIC)

    env.user.find(marker="refresh-devices").click()
    await settle()

    await env.user.should_see(marker=device_marker(MIC.id))
    env.user.find(marker="stop").click()
    await settle()


async def test_a_mis_click_on_a_live_device_asks_before_it_leaves_the_recording(
    env: Env,
) -> None:
    await _start_recording(env)
    env.user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle()
    assert env.controller.recorder_status().devices == {MIC.id, SPEAKERS.id}

    env.user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle()
    await env.user.should_see("Stop recording 'Speakers B'?")
    assert env.controller.recorder_status().devices == {MIC.id, SPEAKERS.id}
    assert _button(env, "confirm").text == "Remove"
    env.user.find(marker="confirm").click()
    await settle()

    assert env.controller.recorder_status().devices == {MIC.id}
    env.user.find(marker="stop").click()
    await settle()


async def test_a_selected_device_that_is_unplugged_is_named(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    env.backend.devices.remove(MIC)

    env.user.find(marker="refresh-devices").click()
    await settle()

    await env.user.should_see("Selected but not connected: Mic A")
    assert not _button(env, "start").enabled


async def _unplug_selected(env: Env, *devices: AudioDevice) -> None:
    for device in devices:
        if device.id not in env.controller.selected:
            env.user.find(marker=device_marker(device.id)).click()
            await settle()
        env.backend.devices.remove(device)
    env.user.find(marker="refresh-devices").click()
    await _until(lambda: not any(d in env.controller.devices for d in devices))


async def test_a_selected_device_that_comes_back_shows_up_without_a_refresh(env: Env) -> None:
    await _unplug_selected(env, MIC)
    await env.user.should_see("Selected but not connected: Mic A")

    env.backend.devices.insert(0, MIC)  # plugged in again, or a KVM switch turned back
    env.clock.advance(LOOK_FIRST_S)
    await _until(lambda: MIC in env.controller.devices)

    await env.user.should_not_see("Selected but not connected")
    env.user.find(marker=device_marker(MIC.id))
    assert _button(env, "start").enabled


async def test_the_missing_devices_hint_can_be_hidden_until_another_goes_missing(
    env: Env,
) -> None:
    await _unplug_selected(env, MIC)

    env.user.find(marker="hide-missing-devices").click()
    await settle()
    await env.user.should_not_see("Selected but not connected")

    await _unplug_selected(env, SPEAKERS)
    await env.user.should_see("Selected but not connected: Mic A, Speakers B")


async def test_no_devices_found_says_what_to_check(env: Env) -> None:
    env.backend.devices.clear()

    env.user.find(marker="refresh-devices").click()
    await settle()

    await env.user.should_see("Microphone and System Audio Recording")


async def test_escape_in_the_title_drops_what_was_typed(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    title = env.user.find(marker=f"title:{run_id}")

    title.type("Typo")
    title.trigger("keydown.escape")
    await settle()

    assert env.store.load_notes(run_id).title is None
    [field] = title.elements
    assert isinstance(field, ui.input)
    assert field.value == ""


async def test_the_confirmation_can_be_answered_from_the_keyboard(env: Env) -> None:
    assert "autofocus" in _button(env, "confirm").props


async def test_a_stored_hugging_face_token_can_be_replaced(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle()
    await env.user.should_see(marker="hf-stored")
    await env.user.should_not_see(marker="hf-token")

    env.user.find(marker="hf-replace").click()
    await settle()
    env.user.find(marker="hf-token").type("hf_replacement")
    env.user.find(marker="hf-save").click()

    await _until(lambda: env.user.notify.contains("Speaker separation is ready"), deadline_s=10)
    assert env.controller._s.hub.token() == "hf_replacement"
    await settle()
    await env.user.should_not_see(marker="hf-token")
    await env.user.should_see(marker="hf-stored")


async def test_a_running_job_shows_its_percentage_in_the_list_and_under_the_title(
    hanging_env: Env,
) -> None:
    env = hanging_env
    run_id = await _start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.user.find(marker="stop").click()
    await settle()
    await _until(lambda: (s := env.jobs.status(run_id)) is not None and s.state is JobState.RUNNING)

    with env.jobs._lock:
        env.jobs._statuses[run_id] = env.jobs._statuses[run_id].with_progress("Transcribing", 0.42)

    await _until(lambda: _badge_text(env, run_id) == "Transcribing 42 %", deadline_s=5)
    await env.user.should_see("Transcribing (42 %)")
    env.user.find(marker=f"abort:{run_id}").click()
    await settle()


def _badge_text(env: Env, run_id: str) -> str:
    badge = env.user.find(marker=f"status:{run_id}").elements.pop()
    assert isinstance(badge, ui.badge)
    return str(badge.text)


async def test_an_untitled_recording_does_not_show_its_date_twice(env: Env) -> None:
    _old_runs(env, 1)
    env.user.find(marker="refresh-runs").click()
    await settle()

    date = format_created(NOW.replace(day=1))
    labels = _labels(env.user)
    assert labels.count(date) == 1  # the title; the subtitle only adds the length
    assert "1:00" in labels
    assert f"{date} · 1:00" not in labels


@pytest.mark.parametrize(
    ("platform", "current", "offered"),
    [
        ("darwin", ComputeDevice.CPU, {ComputeDevice.CPU}),
        ("darwin", ComputeDevice.CUDA, {ComputeDevice.CPU, ComputeDevice.CUDA}),
        ("win32", ComputeDevice.CPU, {ComputeDevice.CPU, ComputeDevice.CUDA}),
        ("linux", ComputeDevice.CUDA, {ComputeDevice.CPU, ComputeDevice.CUDA}),
    ],
)
def test_the_graphics_card_is_not_offered_where_it_can_never_work(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    current: ComputeDevice,
    offered: set[ComputeDevice],
) -> None:
    monkeypatch.setattr(sys, "platform", platform)

    assert set(device_choices(current)) == offered


async def test_a_refused_copy_is_not_reported_as_done(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    env.clipboard.allowed = False

    env.user.find(marker=f"copy:{run_id}").click()
    await settle()

    assert env.user.notify.contains("could not be copied")
    assert not env.user.notify.contains("copied to the clipboard")


async def test_presses_that_arrive_while_a_start_is_running_are_ignored(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    release = threading.Event()
    env.backend.slow_open = release
    env.user.find(marker="start").click()
    await _poll(env.backend.opening.is_set, deadline_s=5)

    await env.page.start()  # the second press of a double click
    await env.page.pause_or_resume()
    await env.page.stop()

    release.set()
    await settle()
    assert env.controller.recorder_status().state is RecorderState.RECORDING
    assert not env.user.notify.contains("already")
    env.user.find(marker="stop").click()
    await settle()


async def test_a_speaker_that_plays_nothing_is_reported_once_per_silence(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = [RecorderStatus(state=RecorderState.IDLE)]
    monkeypatch.setattr(env.controller, "recorder_status", lambda: status[0])
    assert env.user.client
    client = env.user.client

    async def tick_with(silent: frozenset[str]) -> None:
        status[0] = RecorderStatus(
            state=RecorderState.RECORDING,
            run_id="2026-11-26_09-30-00",
            devices=frozenset({SPEAKERS.id}),
            silent=silent,
        )
        with client:
            await env.page.tick()

    def reports() -> int:
        return sum("Nothing has played on Speakers B" in m for m in env.user.notify.messages)

    await tick_with(frozenset({SPEAKERS.id}))
    await tick_with(frozenset({SPEAKERS.id}))
    assert reports() == 1
    await tick_with(frozenset())
    await tick_with(frozenset({SPEAKERS.id}))

    assert reports() == 2


async def test_a_recording_that_paused_by_itself_says_why_once(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    notice = "The computer was asleep for 42 minutes, so the recording was paused."
    status = RecorderStatus(state=RecorderState.PAUSED, run_id="2026-11-26_09-30-00", notice=notice)
    monkeypatch.setattr(env.controller, "recorder_status", lambda: status)
    assert env.user.client
    with env.user.client:
        await env.page.tick()
        await env.page.tick()

    assert sum(notice in m for m in env.user.notify.messages) == 1
