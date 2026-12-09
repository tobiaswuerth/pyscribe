import pytest
from fake_audio_libs import FakeCatapWorld, FakeSoundDeviceWorld, build_backend
from fake_portaudio import sd_device

from pyscribe.domain.devices import DeviceKind


def test_microphones_come_from_portaudio_and_speakers_from_core_audio_taps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sounddevice = FakeSoundDeviceWorld(
        [sd_device("Example Mic", inputs=1), sd_device("Fixture Speaker", inputs=0, outputs=2)]
    )
    tap = FakeCatapWorld()
    libraries = {"sounddevice": sounddevice.module, "catap": tap.module}
    backend = build_backend(monkeypatch, "macos", "MacBackend", libraries)

    devices = backend.list_devices()
    for device in devices:
        backend.open_stream(device, lambda *_: None)

    assert [(d.name, d.kind) for d in devices] == [
        ("Example Mic", DeviceKind.INPUT),
        ("Fixture Speaker", DeviceKind.OUTPUT),
    ]
    assert len(sounddevice.streams) == 1
    assert tap.recorded == ["Fixture Speaker"]
