"""The recorder as the test_recorder_* files drive it: pumped by the test, on a fake clock."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
from fakes import FakeBackend, FakeClock, make_device

from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.storage.runs import RunStore

RATE = 1000  # frames per second keeps the arithmetic readable
NOW = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)


def recorder_env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    """Make a recorder the test pumps, a microphone and a speaker at RATE, a clock and a store."""
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    out = make_device("Speakers B", DeviceKind.OUTPUT, RATE)
    backend = FakeBackend(devices=[mic, out])
    clock = FakeClock()
    store = RunStore(tmp_path)
    recorder = Recorder(backend, store, clock=clock, wall_clock=lambda: NOW, pump=None)
    return recorder, backend, clock, store


def track_audio(store: RunStore, run_id: str, file: str) -> npt.NDArray[np.float32]:
    """Read the frames of a track file, which must be at RATE."""
    data, rate = sf.read(store.folders.run_dir(run_id) / file, dtype="float32")
    assert rate == RATE
    return np.asarray(data, dtype=np.float32)
