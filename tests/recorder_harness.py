from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
from fake_services import SwitchStore
from fakes import FakeBackend, FakeClock, make_device

from pyscribe.audio.recorder import Recorder
from pyscribe.audio.run_files import OpenTrack, RunFiles, open_flac
from pyscribe.domain.devices import DeviceKind
from pyscribe.storage.runs import RunStore

RATE = 1000  # frames per second keeps the arithmetic readable
NOW = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)


def recorder_env(
    tmp_path: Path, open_track: OpenTrack = open_flac
) -> tuple[Recorder, FakeBackend, FakeClock, SwitchStore]:
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    out = make_device("Speakers B", DeviceKind.OUTPUT, RATE)
    backend = FakeBackend(devices=[mic, out])
    clock = FakeClock()
    store = SwitchStore(tmp_path)
    files = RunFiles(store, wall_clock=lambda: NOW, clock=clock, open_track=open_track)
    recorder = Recorder(backend, files, pump=None)
    return recorder, backend, clock, store


def track_audio(store: RunStore, run_id: str, file: str) -> npt.NDArray[np.float32]:
    data, rate = sf.read(store.folders.run_dir(run_id) / file, dtype="float32")
    assert rate == RATE
    return np.asarray(data, dtype=np.float32)
