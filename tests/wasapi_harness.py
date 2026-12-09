"""The WASAPI backend on a fake PyAudioWPatch, as the test_wasapi_* files drive it."""

import pytest
from fake_audio_libs import FakePyAudioWorld, build_backend
from fake_portaudio import wasapi_device
from fakes import FakeClock

from pyscribe.audio.backend import AudioBackend

MIC = "Headset Mic"
LOOPBACK = "Headset Speaker [Loopback]"
"""The two endpoints Windows sets up again when a call app switches a headset to calls."""


def wasapi_backend(
    monkeypatch: pytest.MonkeyPatch, world: FakePyAudioWorld, clock: FakeClock
) -> AudioBackend:
    return build_backend(
        monkeypatch, "wasapi", "WasapiBackend", {"pyaudiowpatch": world.module}, clock
    )


def headset() -> FakePyAudioWorld:
    return FakePyAudioWorld(
        [
            wasapi_device(MIC, inputs=2),
            wasapi_device(LOOPBACK, loopback=True, inputs=2),
            wasapi_device("Headset Speaker", inputs=0),
        ]
    )
