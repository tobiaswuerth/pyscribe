import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict, Unpack

from engine_targets import echo
from fake_core import PlayingRunner, Script
from fake_services import (
    SwitchFolderLock,
    SwitchJobs,
    SwitchRecorder,
    SwitchSettingsStore,
    SwitchStore,
)
from fakes import FakeBackend, FakeClock, FakeHub, FakeSummarizer, SwitchDisk, make_device
from hang_guards import WAIT_S, poll
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.permission import MicrophonePermission
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Progress, Recognized
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.runners import GpuSwitch, Runner
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.search import RunSearch
from pyscribe.ui.control.services import Services
from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.page import FOCUS_EVENT, Page

NOW = datetime(2026, 11, 26, 9, 30).astimezone()
MIC = make_device("Mic A", DeviceKind.INPUT, 1000)
SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT, 1000)


@dataclass
class FakeDialogs:
    folder: Path | None = None
    audio: Path | None = None

    picked_for: list[str] = field(default_factory=list[str])
    opened: list[str] = field(default_factory=list[str])
    open_problem: str | None = None

    async def pick_folder(self, start: Path, title: str) -> Path | None:
        del start
        self.picked_for.append(title)
        return self.folder

    async def pick_audio_file(self) -> Path | None:
        return self.audio

    def show_folder(self, folder: Path) -> None:
        self._open(str(folder))

    def open_page(self, url: str) -> None:
        self._open(url)

    def _open(self, target: str) -> None:
        if self.open_problem is not None:
            raise OSError(self.open_problem)
        self.opened.append(target)


@dataclass(frozen=True)
class Machine:
    apple_silicon: bool = False
    microphones: MicrophonePermission | None = None
    native_window: bool = True


ANY_PC = Machine()


@dataclass
class FakeClipboard:
    texts: list[str] = field(default_factory=list[str])
    allowed: bool = True

    async def copy(self, text: str) -> bool:
        if self.allowed:
            self.texts.append(text)
        return self.allowed


@dataclass
class FakePlacing:
    where: tuple[int, int, int, int] | None = None

    def place(self, x: int, y: int, width: int, height: int) -> None:
        self.where = (x, y, width, height)


@dataclass
class Env:
    user: User
    controller: AppController
    jobs: SwitchJobs
    store: SwitchStore
    clock: FakeClock
    backend: FakeBackend
    dialogs: FakeDialogs
    clipboard: FakeClipboard
    settings_store: SwitchSettingsStore
    recorder: SwitchRecorder
    summarizer: FakeSummarizer
    disk: SwitchDisk
    placing: FakePlacing | None

    @property
    def page(self) -> Page:
        return PAGES[-1]


Play = Callable[[EngineRequest], Script]


def hang_play(request: EngineRequest) -> list[EngineEvent]:
    del request
    return [Progress("Hanging", 0.1)]


def echo_play(request: EngineRequest) -> list[EngineEvent]:
    events: list[EngineEvent] = []
    transcript = echo(
        request,
        lambda *reported: events.append(Progress(*reported)),
        lambda words: events.append(Recognized(tuple(words))),
    )
    return [*events, Done(transcript)]


async def page_env(
    tmp_path: Path,
    play: Play,
    hub: FakeHub | None = None,
    search: Callable[[RunStore], RunSearch] = RunSearch,
    *,
    machine: Machine = ANY_PC,
) -> AsyncIterator[Env]:
    settings_store = SwitchSettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs"))
    store = SwitchStore(tmp_path / "runs")
    backend = FakeBackend(devices=[MIC, SPEAKERS])
    clock = FakeClock()
    disk = SwitchDisk()
    files = RunFiles(store, wall_clock=lambda: NOW, clock=clock, open_track=disk)
    recorder = SwitchRecorder(backend, files, pump=None)
    jobs = SwitchJobs(store, now=lambda: NOW, clock=clock.now)
    summarizer = FakeSummarizer()
    folder_lock = SwitchFolderLock(tmp_path / "runs")

    def runner(engine: EngineHost, *, gpu: GpuSwitch | None = None) -> Runner:
        del engine, gpu  # the played transcription runs in no engine at all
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
        apple_silicon=machine.apple_silicon,
        microphones=machine.microphones,
        summarizer=summarizer,
        stop_summaries=lambda: None,
        hub=(hub or FakeHub()).hub(tmp_path / "models"),
        folder_lock=folder_lock,
        clock=clock.now,
        search=search,
    )
    dialogs, clipboard = FakeDialogs(), FakeClipboard()
    placing = FakePlacing() if machine.native_window else None
    PAGES.clear()
    with ExitStack() as cleanup:
        cleanup.callback(folder_lock.close)
        cleanup.callback(jobs.shutdown)
        controller = AppController(services, settings_store.load())
        controller.devices.refresh()
        controller.automatic.start()
        cleanup.callback(controller.automatic.stop)
        controller.cleanup.start()
        cleanup.callback(controller.cleanup.stop)
        jobs.start()

        async def build() -> None:
            PAGES.append(Page(controller, dialogs, clipboard, placing))
            await PAGES[-1].render()

        async with user_simulation(build) as user:
            # NiceGUI serves a root function with 3 s to build its page, on the real clock; a page
            # of the harness's own may take as long as any other wait of the tests.
            ui.page("/", response_timeout=WAIT_S)(build)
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
                disk,
                placing,
            )


PAGES: list[Page] = []


async def settle() -> None:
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
    """Wait for the folder reads it starts, not for a slow recorder call (a test may hold one)."""
    for page in PAGES:
        await page.tick()
    await poll(lambda: not any(page.listing.reading for page in PAGES))


async def until(predicate: Callable[[], bool]) -> None:
    await poll(predicate, catch_up)
    await catch_up()


async def start_recording(env: Env) -> str:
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
    await sees(user, marker=f"transcript-menu:{run_id}")  # the page has caught up with the job
    return run_id


def is_listed(user: User, run_id: str) -> bool:
    return has_marker(user, f"run:{run_id}")


def label_texts(user: User) -> list[str]:
    return [e.text for e in user.find(kind=ui.label).elements]


def tip_texts(user: User) -> list[str]:
    return [str(e.text) for e in user.find(kind=ui.tooltip).elements]


def item_text(item: ui.menu_item) -> str:
    # NiceGUI keeps a menu item's text in the item's first section.
    [section, *_] = [e for e in item.descendants() if isinstance(e, ui.item_section)]
    return str(section.text)


def labels_in(user: User, marker: str) -> list[str]:
    root = marked(user, marker, ui.element)
    return [e.text for e in root.descendants() if isinstance(e, ui.label)]


def element_of[T: ui.element](user: User, marker: str, kind: type[T]) -> T:
    [element] = user.find(marker=marker).elements
    assert isinstance(element, kind)
    return element


def shows(user: User, target: str | None = None, *, marker: str | None = None) -> bool:
    if target is not None and user.notify.contains(target):
        return True
    try:
        _ = user.find(target) if target is not None else user.find(marker=marker)
    except AssertionError:
        return False
    return True


def has_marker(user: User, marker: str) -> bool:
    return shows(user, marker=marker)


async def sees(user: User, target: str | None = None, *, marker: str | None = None) -> None:
    await poll(lambda: shows(user, target, marker=marker), what=f"{target or marker} not shown")


async def hides(user: User, target: str | None = None, *, marker: str | None = None) -> None:
    await poll(lambda: not shows(user, target, marker=marker), what=f"{target or marker} shown")


def is_enabled(user: User, marker: str) -> bool:
    return bool(marked(user, marker, ui.button).enabled)


def marked[T: ui.element](user: User, marker: str, kind: type[T]) -> T:
    """Find the element whether it is shown or hidden (user.find sees shown ones only)."""
    assert user.client
    [element] = [e for e in user.client.elements.values() if marker in e._markers]
    assert isinstance(element, kind)
    return element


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


def reload_folder(user: User) -> None:
    user.find(marker="window").trigger(FOCUS_EVENT)


async def select_run(env: Env, run_id: str) -> None:
    reload_folder(env.user)
    await settle()
    env.user.find(marker=f"run:{run_id}").click()
    await settle()
