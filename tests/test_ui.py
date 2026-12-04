"""The page, driven like a user through NiceGUI's simulated browser."""

import asyncio
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fakes import (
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
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.jobs import JobState
from pyscribe.domain.notes import RunNotes, SummaryModel
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.engine.hub import Access
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.runs import INFO_FILE, RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.summary.claude_cli import Notes
from pyscribe.ui.controller import AppController, Services
from pyscribe.ui.page import PAGE_SIZE, Page, device_marker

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

    def copy(self, text: str) -> None:
        self.texts.append(text)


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
    page: Page


async def _env(tmp_path: Path, target: str, hub: FakeHub | None = None) -> AsyncIterator[Env]:
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs"))
    store = RunStore(tmp_path / "runs")
    backend = FakeBackend(devices=[MIC, SPEAKERS])
    clock = FakeClock()
    recorder = Recorder(backend, store, clock=clock, wall_clock=lambda: NOW, run_loop=False)
    jobs = JobManager(store, now=lambda: NOW)
    summarizer = FakeSummarizer()

    def runner() -> Runner:
        return LocalRunner(target)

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
        hub=(hub or FakeHub()).hub(tmp_path / "models"),
    )
    controller = AppController(services)
    controller.refresh_devices()
    jobs.start()
    dialogs, clipboard = FakeDialogs(), FakeClipboard()
    pages: list[Page] = []

    def build() -> None:
        pages.append(Page(controller, dialogs, clipboard))
        pages[-1].render()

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
                pages[-1],
            )
    finally:
        jobs.shutdown()


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in _env(tmp_path, "engine_targets:echo"):
        yield e


@pytest.fixture
async def hanging_env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in _env(tmp_path, "engine_targets:hang"):
        yield e


async def settle() -> None:
    """Let NiceGUI run the refreshes it scheduled as background tasks."""
    for _ in range(10):
        await asyncio.sleep(0)


async def _until(predicate: Callable[[], bool], deadline_s: float = 30) -> None:
    for _ in range(int(deadline_s / 0.05)):
        if predicate():
            return
        await asyncio.sleep(0.05)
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
    assert env.controller.transcription.backend == "remote"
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
    user.find(marker="settings").click()
    await settle()
    user.find(marker="backend").click()
    user.find("Remote worker").click()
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

    await _until(lambda: user.notify.contains("Summary ready"), deadline_s=10)
    await settle()
    await user.should_see("Plan für Q1")  # the title, in the list and the heading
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
    async for e in _env(tmp_path, "engine_targets:echo", FakeHub(token=None)):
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
    async for e in _env(tmp_path, "engine_targets:boom"):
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

    await env.user.should_see("No devices found.")
    await env.user.should_not_see("Mic A")


async def test_a_device_that_cannot_be_metered_shows_why(env: Env) -> None:
    env.backend.fail_open.add(MIC.id)

    env.user.find(marker="refresh-devices").click()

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
    async for e in _env(tmp_path, "engine_targets:echo", FakeHub(cached=cached)):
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
    async for e in _env(tmp_path, "engine_targets:echo", rejecting_hub):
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

    env.page.confirm()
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

    def summarize(self, transcript: str, model: SummaryModel) -> Notes:
        del transcript, model
        self.calls += 1
        self.started.set()
        assert self.release.wait(timeout=10)
        return Notes("T", "## Summary\n\nM")


async def test_a_second_summary_request_is_refused_while_one_runs(env: Env) -> None:
    run_id = await _transcribed_recording(env)
    slow = _SlowSummarizer()
    env.controller._s = replace(env.controller._s, summarizer=slow)
    first = asyncio.create_task(env.page.summarize(run_id))
    await _until(slow.started.is_set, deadline_s=10)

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
    env.page.tick()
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
