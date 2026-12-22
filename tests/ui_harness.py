import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict, Unpack

from controller_harness import Wiring, wired_services
from engine_targets import echo
from fake_core import PlayingRunner, Script
from fake_services import (
    SwitchJobs,
    SwitchRecorder,
    SwitchSettingsStore,
    SwitchStore,
)
from fakes import FakeBackend, FakeClock, FakeHub, FakeSummarizer, SwitchDisk
from hang_guards import WAIT_S, poll
from nicegui import ui
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation
from samples import MIC, NOW, SPEAKERS
from ui_texts import notified, showing

from pyscribe.audio.permission import MicrophonePermission
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Progress, Recognized
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.runners import GpuSwitch, Runner
from pyscribe.storage.runs import RunStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.search import RunSearch
from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.page import FOCUS_EVENT, Page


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
    newest_version: Callable[[], str | None] = lambda: None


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
class Pages:
    built: list[Page] = field(default_factory=list[Page])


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
    pages: Pages

    @property
    def page(self) -> Page:
        return self.pages.built[-1]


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
    clock = FakeClock()

    def runner(engine: EngineHost, *, gpu: GpuSwitch | None = None) -> Runner:
        del engine, gpu  # the played transcription runs in no engine at all
        return PlayingRunner(play)

    wiring = Wiring(
        devices=(MIC, SPEAKERS),
        selected_devices=(),
        local_runner=runner,
        apple_silicon=machine.apple_silicon,
        microphones=machine.microphones,
        hub=hub or FakeHub(),
        search=search,
        newest_version=machine.newest_version,
    )
    dialogs, clipboard = FakeDialogs(), FakeClipboard()
    placing = FakePlacing() if machine.native_window else None
    pages = Pages()
    with wired_services(tmp_path, clock, wiring) as wired, ExitStack() as cleanup:
        controller = AppController(wired.services, wired.settings_store.load())
        controller.devices.refresh()
        controller.automatic.start()
        cleanup.callback(controller.automatic.stop)
        controller.cleanup.start()
        cleanup.callback(controller.cleanup.stop)
        wired.jobs.start()

        async def build() -> None:
            pages.built.append(Page(controller, dialogs, clipboard, placing))
            await pages.built[-1].render()

        async with user_simulation(build) as user:
            # NiceGUI serves a root function with 3 s to build its page, on the real clock; a page
            # of the harness's own may take as long as any other wait of the tests.
            ui.page("/", response_timeout=WAIT_S)(build)
            await user.open("/")
            yield Env(
                user,
                controller,
                wired.jobs,
                wired.store,
                clock,
                wired.backend,
                dialogs,
                clipboard,
                wired.settings_store,
                wired.recorder,
                wired.summarizer,
                wired.disk,
                placing,
                pages,
            )


async def settle(env: Env) -> None:
    for _ in range(10):
        await asyncio.sleep(0)
    await catch_up(env)
    # One condition, not two in turn: a call that ends starts its folder read in the same step.
    await poll(
        lambda: (
            not any(
                page.listing.reading or page.w.background.busy.locked() for page in env.pages.built
            )
        )
    )
    for _ in range(10):
        await asyncio.sleep(0)


async def catch_up(env: Env) -> None:
    """Wait for the folder reads it starts, not for a slow recorder call (a test may hold one)."""
    for page in env.pages.built:
        await page.tick()
    await poll(lambda: not any(page.listing.reading for page in env.pages.built))


async def until(env: Env, predicate: Callable[[], bool]) -> None:
    await poll(predicate, lambda: catch_up(env))
    await catch_up(env)


async def start_recording(env: Env) -> str:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    env.user.find(marker="start").click()
    await settle(env)
    run_id = env.controller.recording.status().run_id
    assert run_id is not None
    return run_id


async def transcribed_recording(env: Env) -> str:
    user = env.user
    run_id = await start_recording(env)
    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    user.find(marker="stop").click()
    await settle(env)
    await until(
        env, lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.DONE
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
    if target is not None:
        return notified(user, target) or bool(showing(user, target))
    try:
        _ = user.find(marker=marker)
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


def elements_marked(user: User, wanted: Callable[[str], bool]) -> list[ui.element]:
    """Find the elements with a marker `wanted` accepts, hidden or shown.

    user.find sees shown ones only. This is the one place that reads NiceGUI's private markers.
    """
    assert user.client
    return [e for e in user.client.elements.values() if any(wanted(m) for m in e._markers)]


def markers_from(user: User, prefix: str) -> list[str]:
    found = elements_marked(user, lambda m: m.startswith(prefix))
    return [marker for element in found for marker in element._markers if marker.startswith(prefix)]


def marked[T: ui.element](user: User, marker: str, kind: type[T]) -> T:
    [element] = elements_marked(user, lambda m: m == marker)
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
    await settle(env)
    env.user.find(marker=f"run:{run_id}").click()
    await settle(env)
