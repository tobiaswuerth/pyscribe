"""Real audio through this OS's adapter, against virtual devices that CI sets up.

Run with `pytest -m audio_devices` and these variables (see .github/workflows/ci.yml):
PYSCRIBE_TEST_DEVICES  comma-separated device ids that hear what is played, e.g.
                       "input:BlackHole 2ch" or "input:PyScribe-Mic,output:PyScribe-Speaker"
PYSCRIBE_TEST_OUTPUT   output device the test plays a tone into, e.g. "BlackHole 2ch"
"""

import importlib
import os
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

from pyscribe.audio.backend import AudioBackend, Block
from pyscribe.audio.platform import default_backend
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import AudioDevice
from pyscribe.storage.runs import RunStore

pytestmark = pytest.mark.audio_devices

TONE_HZ = 440.0
TONE_S = 2.0
PLAY_RATE = 48_000
DEVICES = [d for d in os.environ.get("PYSCRIBE_TEST_DEVICES", "").split(",") if d]


def _device(backend: AudioBackend, device_id: str) -> AudioDevice:
    devices = {d.id: d for d in backend.list_devices()}
    assert device_id in devices, f"{device_id!r} is not among {sorted(devices)}"
    return devices[device_id]


def _play_tone() -> None:
    t = np.arange(round(TONE_S * PLAY_RATE)) / PLAY_RATE
    tone = (0.5 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)
    play: Callable[[npt.NDArray[np.float32], int, str], None] = importlib.import_module(
        f"players_{sys.platform}"
    ).play
    play(tone, PLAY_RATE, os.environ["PYSCRIBE_TEST_OUTPUT"])


def _dominant_hz(audio: npt.NDArray[np.float32], rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(audio))
    return float(np.fft.rfftfreq(audio.size, 1 / rate)[int(np.argmax(spectrum))])


@pytest.mark.parametrize("device_id", DEVICES)
def test_a_tone_played_into_the_device_is_recorded(device_id: str, tmp_path: Path) -> None:
    backend = default_backend()
    device = _device(backend, device_id)
    store = RunStore(tmp_path / "runs")
    recorder = Recorder(backend, store, wall_clock=lambda: datetime.now(UTC))

    run_id = recorder.start([device])
    try:
        _play_tone()
    finally:
        info = recorder.stop()

    data, rate = sf.read(store.run_dir(run_id) / info.tracks[0].file, dtype="float32")
    audio = np.asarray(data, dtype=np.float32)
    assert float(np.sqrt(np.mean(audio**2))) > 0.01, "silence: the device delivered no audio"
    assert abs(_dominant_hz(audio, rate) - TONE_HZ) < 5


@pytest.mark.parametrize("device_id", DEVICES)
def test_two_apps_can_record_the_same_device_at_once(device_id: str) -> None:
    """Like PyScribe and Teams on one microphone: neither may lock the other out."""
    backend = default_backend()
    device = _device(backend, device_id)
    heard: list[list[float]] = [[], []]
    lock = threading.Lock()

    def listener(index: int) -> Callable[[Block, float], None]:
        def on_block(block: Block, _captured_at: float) -> None:
            with lock:
                heard[index].append(float(np.abs(block).max(initial=0.0)))

        return on_block

    first = backend.open_stream(device, listener(0))
    second = backend.open_stream(device, listener(1))
    try:
        _play_tone()
    finally:
        first.close()
        second.close()

    assert max(heard[0], default=0.0) > 0.05
    assert max(heard[1], default=0.0) > 0.05
