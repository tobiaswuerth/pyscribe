"""The page in NiceGUI's simulated browser, with fakes for everything it drives.

Shared by the UI tests: `page_env` builds a window on a temporary folder; the helpers wait
for what the page does off its event loop and store recordings as a user would have them.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict, Unpack

from engine_targets import echo
from fake_core import PlayingRunner
from fakes import (
    WAIT_S,
    FakeBackend,
    FakeClock,
    FakeHub,
    FakeSummarizer,
    make_device,
)
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Progress
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import Runner
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.services import Services
from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.page import Page

NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
MIC = make_device("Mic A", DeviceKind.INPUT, 1000)
SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT, 1000)


@dataclass
class FakeDialogs:
    folder: Path | None = None
    audio: Path | None = None

    picked_for: list[str] = field(default_factory=list[str])
    """The title of each folder dialog opened, so a test sees what it asked for."""

    async def pick_folder(self, start: Path, title: str) -> Path | None:
        del start
        self.picked_for.append(title)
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


def hang_play(request: EngineRequest) -> list[EngineEvent]:
    """Report a stage, then run until aborted, as engine_targets.hang does."""
    del request
    return [Progress("Hanging", 0.1)]


def echo_play(request: EngineRequest) -> list[EngineEvent]:
    """engine_targets.echo's progress and transcript: one utterance per track."""
    events: list[EngineEvent] = []
    transcript = echo(request, lambda stage, fraction: events.append(Progress(stage, fraction)))
    return [*events, Done(transcript)]


async def page_env(tmp_path: Path, play: Play, hub: FakeHub | None = None) -> AsyncIterator[Env]:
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
    controller.devices.refresh()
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


PAGES: list[Page] = []
"""Every page the simulated browser opened in the running test, the newest last."""


async def settle() -> None:
    """Let NiceGUI run what it scheduled and every page catch up; wait for the calls it started."""
    for _ in range(10):
        await asyncio.sleep(0)
    await catch_up()
    # One condition, not two in turn: a call that ends starts its folder read in the same step.
    await poll(
        lambda: not any(page.listing.reading or page.w.background.busy.locked() for page in PAGES)
    )
    for _ in range(10):
        await asyncio.sleep(0)


async def catch_up() -> None:
    """Have every page take in the latest state now, as its timer would on its next tick.

    Waits for the folder reads that starts, not for a slow recorder call (a test may hold one).
    """
    for page in PAGES:
        await page.tick()
    await poll(lambda: not any(page.listing.reading for page in PAGES))


async def until(predicate: Callable[[], bool], deadline_s: float = WAIT_S) -> None:
    """Wait for work done off the event loop, every page catching up as it goes and after it."""
    await poll(predicate, deadline_s, between=catch_up)
    await catch_up()


async def poll(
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


async def start_recording(env: Env) -> str:
    """Select the microphone, press Record, and return the new run's id."""
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    env.user.find(marker="start").click()
    await settle()
    run_id = env.controller.recording.status().run_id
    assert run_id is not None
    return run_id


async def transcribed_recording(env: Env) -> str:
    user = env.user
    run_id = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    user.find(marker="stop").click()
    await settle()
    await until(
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.DONE
    )
    await user.should_see("Transcribed")
    return run_id


def is_listed(user: User, run_id: str) -> bool:
    return has_marker(user, f"run:{run_id}")


def label_texts(user: User) -> list[str]:
    return [e.text for e in user.find(kind=ui.label).elements]


def element_of[T: ui.element](user: User, marker: str, kind: type[T]) -> T:
    [element] = user.find(marker=marker).elements
    assert isinstance(element, kind)
    return element


def has_marker(user: User, marker: str) -> bool:
    try:
        user.find(marker=marker)
    except AssertionError:
        return False
    return True


def is_enabled(user: User, marker: str) -> bool:
    return bool(element_of(user, marker, ui.button).enabled)


def long_transcript() -> Transcript:
    long = Utterance(start=0, end=1, speaker="Speaker 1", text=" ".join(["wort"] * 1200))
    short = Utterance(start=1, end=2, speaker="Speaker 2", text="delta epsilon")
    return Transcript(utterances=(long, short), model="m", language="de")


def done_status(model: str = "german-turbo") -> JobStatus:
    return JobStatus(state=JobState.DONE, stage="Done", progress=1.0, model=model)


class RunFields(TypedDict, total=False):
    audio: int
    transcript: Transcript
    status: JobStatus
    notes: RunNotes
    names: tuple[str, ...]
    source: Literal["recording", "import"]
    audio_deleted: bool


def add_run(env: Env, day: int, /, **fields: Unpack[RunFields]) -> RunInfo:
    """Store a recording of 1:02:05 on the given day of the month, with what `fields` name."""
    created = NOW.replace(day=day)
    run_id, path = env.store.folders.create(created)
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


async def select_run(env: Env, run_id: str) -> None:
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{run_id}").click()
    await settle()
