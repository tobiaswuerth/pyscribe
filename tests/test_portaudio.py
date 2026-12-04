import numpy as np
import pytest
from fake_audio_libs import (
    FakeSoundDeviceWorld,
    assert_unplugged_device_is_refused,
    build_backend,
    is_active,
    sd_device,
)
from fakes import FakeClock

from pyscribe.audio.backend import AudioBackend
from pyscribe.domain.devices import DeviceKind


def _world() -> FakeSoundDeviceWorld:
    return FakeSoundDeviceWorld(
        [
            sd_device("Example Mic", inputs=1, rate=44_100.0),
            sd_device("Fixture Speaker", inputs=0, outputs=2),
            sd_device("Example Headset", inputs=2, outputs=2, rate=16_000.0),
        ]
    )


def _backend(
    monkeypatch: pytest.MonkeyPatch, world: FakeSoundDeviceWorld, clock: FakeClock
) -> AudioBackend:
    return build_backend(
        monkeypatch, "portaudio", "PortAudioBackend", {"sounddevice": world.module}, clock
    )


def test_only_devices_with_inputs_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend(monkeypatch, _world(), FakeClock())

    devices = backend.list_devices()

    assert [(d.id, d.kind, d.sample_rate, d.channels) for d in devices] == [
        ("input:Example Mic", DeviceKind.INPUT, 44_100, 1),
        ("input:Example Headset", DeviceKind.INPUT, 16_000, 2),
    ]


def test_a_listing_rescans_only_while_no_stream_is_open(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())

    backend.list_devices()
    assert world.calls == ["terminate", "initialize"]

    stream = backend.open_stream(backend.list_devices()[0], lambda *_: None)
    world.calls.clear()
    backend.list_devices()
    assert world.calls == []

    stream.close()
    backend.list_devices()
    assert world.calls == ["terminate", "initialize"]


def test_a_stream_delivers_mono_blocks_stamped_by_the_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    blocks: list[tuple[list[float], float]] = []

    stream = backend.open_stream(
        backend.list_devices()[1], lambda block, t: blocks.append((block.tolist(), t))
    )
    native = world.streams[0]
    stereo = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
    native.callback(stereo, 2, None, None)

    assert blocks == [([2.0, 3.0], clock.now())]
    assert native.kwargs == {
        "samplerate": 16_000,
        "blocksize": 320,
        "device": 2,
        "channels": 2,
        "dtype": "float32",
    }
    assert is_active(stream)
    stream.close()
    assert not is_active(stream)
    assert native.closed_with == [True]


def test_an_unplugged_device_is_reported_with_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    assert_unplugged_device_is_refused(_backend(monkeypatch, _world(), FakeClock()))


@pytest.mark.parametrize("failure", ["fail_open", "fail_start"])
def test_a_portaudio_error_while_opening_becomes_an_os_error(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    device = backend.list_devices()[0]
    setattr(world, failure, True)

    with pytest.raises(OSError, match=r"no such device|cannot start"):
        backend.open_stream(device, lambda *_: None)

    world.fail_open = world.fail_start = False
    world.calls.clear()
    backend.list_devices()
    assert world.calls == ["terminate", "initialize"]  # a failed open holds no slot


def test_a_stream_that_fails_to_close_is_still_released(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    stream = backend.open_stream(backend.list_devices()[0], lambda *_: None)
    world.fail_close = True

    stream.close()  # must not raise

    world.calls.clear()
    backend.list_devices()
    assert world.calls == ["terminate", "initialize"]
