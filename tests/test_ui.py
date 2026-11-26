"""The page, driven like a user through NiceGUI's simulated browser."""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeBackend, FakeClock, make_device
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.jobs import JobState
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.controller import AppController, Services
from pyscribe.ui.page import build_page, device_marker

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


async def _env(tmp_path: Path, target: str) -> AsyncIterator[Env]:
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs"))
    store = RunStore(tmp_path / "runs")
    backend = FakeBackend(devices=[MIC, SPEAKERS])
    clock = FakeClock()
    jobs = JobManager(store, now=lambda: NOW)

    def runner() -> Runner:
        return LocalRunner(target)

    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=clock),
        recorder=Recorder(backend, store, clock=clock, wall_clock=lambda: NOW, run_loop=False),
        store=store,
        jobs=jobs,
        settings_store=settings_store,
        now=lambda: NOW,
        local_runner=runner,
    )
    controller = AppController(services)
    controller.refresh_devices()
    jobs.start()
    dialogs, clipboard = FakeDialogs(), FakeClipboard()
    try:
        async with user_simulation(lambda: build_page(controller, dialogs, clipboard)) as user:
            await user.open("/")
            yield Env(
                user, controller, jobs, store, clock, backend, dialogs, clipboard, settings_store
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

    user.find(marker=f"transcript:{run_id}").trigger("update:model-value", args=True)
    await settle()
    await user.should_see(marker=f"copy:{run_id}")
    user.find(marker=f"copy:{run_id}").click()
    await settle()
    assert len(env.clipboard.texts) == 1
    assert "] Speaker 1: Hallo aus" in env.clipboard.texts[0]
    assert "] Speaker 2: Hallo aus" in env.clipboard.texts[0]
    assert user.notify.contains("copied")


async def test_pause_and_resume(env: Env) -> None:
    user = env.user
    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    user.find(marker="start").click()
    await settle()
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


async def test_device_can_be_added_while_recording(env: Env) -> None:
    user = env.user
    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    user.find(marker="start").click()
    await settle()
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


async def test_abort_running_transcription(hanging_env: Env) -> None:
    env = hanging_env
    user = env.user
    env.controller.set_auto_transcribe(enabled=False)
    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    user.find(marker="start").click()
    await settle()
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
    user.find(marker="settings").trigger("update:model-value", args=True)
    await settle()
    user.find(marker="run-on").click()
    user.find("Remote worker").click()
    await settle()
    assert env.controller.run_on == "remote"
    await user.should_see(marker="remote-url")
    user.find(marker="remote-url").type("http://gpu-box:8765")
    await settle()
    user.find(marker="remote-token").type("abc")
    await settle()
    user.find(marker="remote-save").click()
    await settle()

    saved = env.settings_store.load().transcription
    assert (saved.backend, saved.remote_url, saved.remote_token) == (
        "remote",
        "http://gpu-box:8765",
        "abc",
    )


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

    env.user.find(marker="browse").click()
    await settle()

    await env.user.should_see("anderer Ordner")
    assert env.settings_store.load().save_dir == tmp_path / "anderer Ordner"
    assert env.store.root == tmp_path / "anderer Ordner"
