import os
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import override

import numpy as np
import pytest
import soundfile as sf
from fake_core import PlayingRunner, Script
from fakes import FakeBackend, FakeClock, FakeHub, FakeSummarizer
from fleurs import Clip
from hang_guards import WAIT_S, wait_released
from samples import MIC, SPEAKERS
from smoke_support import Outside, Smoke

from pyscribe.audio.backend import AudioBackend
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.engine.api import Done, EngineRequest
from pyscribe.engine.hub import HuggingFace
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.runners import GpuSwitch, Runner
from pyscribe.storage.runs import AudioFiles, RunFolders, RunStore
from pyscribe.storage.settings import Settings
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.services import LocalRunners, Services

ENGLISH_SENTENCE = "science is the study of the natural world"
GERMAN_SENTENCE = "Die Wissenschaft bleibt spannend"
RATE = 16_000


class Clips:
    def __init__(self, folder: Path) -> None:
        folder.mkdir()
        self._paths = [folder / f"{number}.wav" for number in range(3)]
        for number, path in enumerate(self._paths):
            sf.write(path, np.full(RATE // 10, 0.1 * number, dtype=np.float32), RATE)

    def __call__(self, language: str) -> list[Clip]:
        text = ENGLISH_SENTENCE if language == "en" else GERMAN_SENTENCE
        return [Clip(path, text) for path in self._paths]


@dataclass
class Transcribing:
    speakers: tuple[str, ...] = ("Speaker 1", "Speaker 2")
    text: str = f"{GERMAN_SENTENCE} {ENGLISH_SENTENCE}"
    script: Callable[[Transcript], Script] = lambda transcript: (Done(transcript),)

    def runner(self) -> Runner:
        return PlayingRunner(self._play)

    def __call__(self, engine: EngineHost, *, gpu: GpuSwitch | None = None) -> Runner:
        del engine, gpu
        return self.runner()

    def _play(self, request: EngineRequest) -> Script:
        begin = max((cut.end_s for cut in request.cuts), default=0.0)
        utterances = tuple(
            Utterance(start=begin + i, end=begin + i + 1, speaker=speaker, text=self.text)
            for i, speaker in enumerate(self.speakers)
        )
        model = request.options.model
        return self.script(Transcript(utterances=utterances, model=model, language="de"))


@dataclass
class Room:
    silent: frozenset[str] = frozenset()
    pace: float = 1.0
    recorder_type: type[Recorder] = Recorder
    backend: FakeBackend = field(default_factory=lambda: FakeBackend(devices=[MIC, SPEAKERS]))
    clock: FakeClock = field(default_factory=FakeClock)
    first: list[threading.Event] = field(default_factory=list[threading.Event])
    _recorders: list[Recorder] = field(default_factory=list[Recorder])

    def recorder(self, backend: AudioBackend, files: RunFiles) -> Recorder:
        self._recorders.append(self.recorder_type(backend, files, pump=None))
        return self._recorders[-1]

    def wait(self, seconds: float) -> None:
        for event in self.first:
            wait_released(event, "what the step waits for never happened")
        self.clock.advance(seconds * self.pace)
        for stream in self.backend.opened:
            if stream.active and stream.device.id not in self.silent:
                stream.emit(seconds * self.pace, at=self.clock.now())
        for recorder in self._recorders:
            recorder.pump()


def always(runner: Callable[[], Runner]) -> LocalRunners:
    def local(engine: EngineHost, *, gpu: GpuSwitch | None = None) -> Runner:
        del engine, gpu
        return runner()

    return local


def fake_outside(tmp_path: Path, room: Room, transcribing: Transcribing) -> Outside:
    return Outside(
        clips=Clips(tmp_path / "clips"),
        backend=lambda: room.backend,
        recorder=room.recorder,
        audio_clock=room.clock,
        hub=hub(tmp_path, FakeHub()),
        local_runner=transcribing,
        clock=room.clock.now,
        wait=room.wait,
        job_deadline_s=WAIT_S,
        abort_deadline_s=WAIT_S,
    )


def hub(tmp_path: Path, fake: FakeHub) -> Callable[[], HuggingFace]:
    return lambda: fake.hub(tmp_path / "models")


Change = Callable[[Services, Settings], tuple[Services, Settings]]


class Controllers:
    def __init__(
        self,
        change: Change = lambda services, settings: (services, settings),
        then: Callable[[AppController], None] = lambda _controller: None,
    ) -> None:
        self.made: list[AppController] = []
        self._change = change
        self._then = then

    def __call__(self, services: Services, settings: Settings) -> AppController:
        controller = AppController(*self._change(services, settings))
        self._then(controller)
        self.made.append(controller)
        return controller


@dataclass
class Unfaithful:
    notes_read: Callable[[RunNotes], RunNotes] = lambda notes: notes
    keeps_deleted: bool = False
    audio_size: int | None = None


class _Folders(RunFolders):
    def __init__(self, root: Path, unfaithful: Unfaithful) -> None:
        super().__init__(root)
        self._unfaithful = unfaithful

    @override
    def delete(self, run_id: str) -> None:
        if not self._unfaithful.keeps_deleted:
            super().delete(run_id)


class _Audio(AudioFiles):
    def __init__(self, store: RunStore, unfaithful: Unfaithful) -> None:
        super().__init__(store)
        self._unfaithful = unfaithful

    @override
    def size(self, run_id: str) -> int:
        if self._unfaithful.audio_size is not None:
            return self._unfaithful.audio_size
        return super().size(run_id)


class UnfaithfulStore(RunStore):
    def __init__(self, root: Path, unfaithful: Unfaithful) -> None:
        super().__init__(root)
        self.folders = _Folders(root, unfaithful)
        self.audio = _Audio(self, unfaithful)
        self._unfaithful = unfaithful

    @override
    def load_notes(self, run_id: str) -> RunNotes:
        return self._unfaithful.notes_read(super().load_notes(run_id))


def unfaithful_store(unfaithful: Unfaithful) -> Callable[[Path], RunStore]:
    return lambda root: UnfaithfulStore(root, unfaithful)


@contextmanager
def smoke_in(tmp_path: Path, outside: Outside) -> Iterator[Smoke]:
    root = tmp_path / "smoke"
    root.mkdir()
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("PATH", os.environ["PATH"])
        smoke = Smoke(root, outside)
        try:
            yield smoke
        finally:
            with ExitStack() as closing:
                closing.callback(smoke.folder_lock.close)
                closing.callback(smoke.engine.close)
                closing.callback(smoke.jobs.shutdown)
                if isinstance(outside.controller, Controllers):
                    for controller in outside.controller.made:
                        closing.callback(controller.shutdown)


def changed(outside: Outside, controllers: Controllers) -> Outside:
    return replace(outside, controller=controllers)


def run(tmp_path: Path, step: Callable[[Smoke], None], outside: Outside) -> None:
    with smoke_in(tmp_path, outside) as smoke:
        step(smoke)


def outside_for(
    tmp_path: Path, controllers: Controllers | None = None, room: Room | None = None
) -> Outside:
    outside = fake_outside(tmp_path, room or Room(), Transcribing())
    return changed(outside, controllers or Controllers())


def summarizing(notes: Notes) -> Change:
    def change(services: Services, settings: Settings) -> tuple[Services, Settings]:
        summarizer = FakeSummarizer(notes=notes)
        return replace(services, summarizer=summarizer, stop_summaries=lambda: None), settings

    return change
