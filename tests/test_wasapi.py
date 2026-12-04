import numpy as np
import pytest
from fake_audio_libs import (
    FakePyAudioWorld,
    assert_unplugged_device_is_refused,
    build_backend,
    is_active,
    wasapi_device,
)
from fakes import FakeClock

from pyscribe.audio.backend import AudioBackend
from pyscribe.domain.devices import DeviceKind


def _world() -> FakePyAudioWorld:
    return FakePyAudioWorld(
        [
            wasapi_device("Example Mic", rate=44_100.0, inputs=1),
            wasapi_device("Fixture Speaker [Loopback]", loopback=True, inputs=2),
            wasapi_device("Fixture Speaker", inputs=0),
            wasapi_device("Other API Mic", host_api=99),
        ]
    )


def _backend(
    monkeypatch: pytest.MonkeyPatch, world: FakePyAudioWorld, clock: FakeClock
) -> AudioBackend:
    return build_backend(
        monkeypatch, "wasapi", "WasapiBackend", {"pyaudiowpatch": world.module}, clock
    )


def test_inputs_and_loopback_twins_of_outputs_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend(monkeypatch, _world(), FakeClock())

    devices = backend.list_devices()

    assert [(d.name, d.kind, d.sample_rate, d.channels) for d in devices] == [
        ("Example Mic", DeviceKind.INPUT, 44_100, 1),
        ("Fixture Speaker", DeviceKind.OUTPUT, 48_000, 2),
    ]
    assert devices[0].id == "input:Example Mic"
    assert devices[1].id == "output:Fixture Speaker"


def test_a_listing_reinitialises_portaudio_only_while_no_stream_is_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())

    backend.list_devices()
    assert len(world.instances) == 1
    backend.list_devices()
    assert [a.terminated for a in world.instances] == [True, False]

    stream = backend.open_stream(backend.list_devices()[0], lambda *_: None)
    backend.list_devices()
    assert len(world.instances) == 3  # no further instance: the open stream keeps the host alive

    stream.close()
    backend.list_devices()
    assert len(world.instances) == 4


def test_a_stream_delivers_mono_blocks_stamped_by_the_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    blocks: list[tuple[list[float], float]] = []
    device = backend.list_devices()[1]

    stream = backend.open_stream(device, lambda block, t: blocks.append((block.tolist(), t)))
    callback = world.streams[0].callback
    stereo = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)

    results = [callback(stereo.tobytes(), 2, None, 0), callback(None, 2, None, 0)]

    assert results == [(None, 0), (None, 0)]
    assert blocks == [([2.0, 3.0], clock.now())]
    assert world.opened[0] == {
        "format": 1,
        "channels": 2,
        "rate": 48_000,
        "input": True,
        "input_device_index": 1,
        "frames_per_buffer": 960,
    }
    assert is_active(stream)
    stream.close()
    assert not is_active(stream)
    assert world.streams[0].calls == ["stop", "close"]


def test_an_empty_buffer_delivers_no_block(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    blocks: list[object] = []
    backend.open_stream(backend.list_devices()[0], lambda block, _t: blocks.append(block))

    world.streams[0].callback(b"", 0, None, 0)

    assert blocks == []


def test_an_unplugged_device_is_reported_with_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    assert_unplugged_device_is_refused(_backend(monkeypatch, _world(), FakeClock()))


def test_a_stream_that_fails_to_stop_is_still_released(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world()
    world.fail_stop = True
    backend = _backend(monkeypatch, world, FakeClock())
    stream = backend.open_stream(backend.list_devices()[0], lambda *_: None)

    stream.close()

    assert world.streams[0].calls == ["stop", "close"]
    backend.list_devices()
    assert world.instances[0].terminated  # the slot was returned: the next listing rescans
