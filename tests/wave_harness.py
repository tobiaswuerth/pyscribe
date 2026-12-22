from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from controller_harness import backend_of
from fakes import FakeClock
from samples import MIC

from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.playback import Playback

SHAPE = np.array([0.0, 0.25, 0.5, 0.125], dtype=np.float32)


class CountingReader:
    """Counts how often the audio of a recording is decoded, which is what takes the time."""

    def __init__(self) -> None:
        self.read: list[str] = []
        self.error: Exception | None = None

    def __call__(
        self, paths: Sequence[Path], *, halted: Callable[[], bool]
    ) -> npt.NDArray[np.float32]:
        del halted
        self.read.append(paths[0].parent.name)
        if self.error is not None:
            raise self.error
        return SHAPE


def playback_with(controller: AppController, reader: CountingReader) -> Playback:
    return Playback(lambda: controller._s.store, read_shape=reader)


def sounding_run(controller: AppController, clock: FakeClock) -> str:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    clock.advance(1.0)
    backend_of(controller).emit(MIC.id, 1.0, at=clock.now())
    controller.recording.stop()
    return run_id


def wave_file(controller: AppController, run_id: str) -> Path:
    return controller._s.store.folders.run_dir(run_id) / "waveform.json"
