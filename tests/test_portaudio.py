import numpy as np
import pytest
from fake_audio_libs import (
    STEREO,
    FakeSoundDeviceWorld,
    PortAudioError,
    assert_unplugged_device_is_refused,
    build_backend,
    is_active,
    one_hot,
)
from fake_portaudio import sd_device
from fakes import FakeClock, make_device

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


def test_two_microphones_with_the_same_name_are_two_devices_that_open_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = FakeSoundDeviceWorld(
        [sd_device("USB Mic", inputs=1), sd_device("USB Mic", inputs=1, rate=16_000.0)]
    )
    backend = _backend(monkeypatch, world, FakeClock())

    first, second = backend.list_devices()
    backend.open_stream(second, lambda *_: None)

    assert (first.id, second.id) == ("input:USB Mic", "input:USB Mic (2)")
    assert second.name == "USB Mic (2)"
    assert world.streams[0].kwargs["device"] == 1
    assert [d.id for d in backend.list_devices()] == [first.id, second.id]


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
    native.callback(STEREO, 2, None, None)

    assert blocks == [([0.5, 0.25], clock.now())]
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
    assert world.calls == ["terminate", "initialize"]


def test_a_stream_portaudio_cannot_answer_for_counts_as_lost_and_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    stream = backend.open_stream(backend.list_devices()[0], lambda *_: None)

    world.fail_active = True

    assert not is_active(stream)
    world.fail_active = False
    assert not is_active(stream)
    [logged] = caplog.records
    assert logged.exc_info is None
    assert logged.getMessage() == (
        "An audio stream counts as lost: Cannot ask the audio stream whether it runs: "
        "Internal PortAudio error"
    )


def test_a_stream_that_cannot_start_is_closed_so_retries_do_not_leak_native_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    device = backend.list_devices()[0]
    world.fail_start = True

    with pytest.raises(OSError, match="cannot start"):
        backend.open_stream(device, lambda *_: None)

    assert [s.closed_with for s in world.streams] == [[True], [True]]


def test_a_stream_that_fails_to_close_is_still_released(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    stream = backend.open_stream(backend.list_devices()[0], lambda *_: None)
    world.fail_close = True

    stream.close()

    world.calls.clear()
    backend.list_devices()
    assert world.calls == ["terminate", "initialize"]


def test_a_microphone_on_one_input_of_an_interface_is_not_recorded_quieter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal = [0.5, -0.25, 0.125]
    world = FakeSoundDeviceWorld([sd_device("Example Interface", inputs=8)])
    backend = _backend(monkeypatch, world, FakeClock())
    blocks: list[list[float]] = []
    backend.open_stream(backend.list_devices()[0], lambda block, _t: blocks.append(block.tolist()))

    world.streams[0].callback(one_hot(8, 5, signal), len(signal), None, None)

    assert blocks == [pytest.approx(signal)]


@pytest.mark.parametrize("error", [RuntimeError("PortAudio is not initialised"), PortAudioError()])
def test_any_failure_of_the_audio_library_is_an_os_error_naming_what_failed(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    world.error = error

    with pytest.raises(OSError, match=r"^Cannot list the audio devices: ") as listing:
        backend.list_devices()
    with pytest.raises(OSError, match=r"^Cannot open 'Example Mic': ") as opening:
        backend.open_stream(make_device("Example Mic"), lambda *_: None)

    assert listing.value.__cause__ is error
    assert opening.value.__cause__ is error


def test_a_microphone_that_macos_set_up_again_opens_while_another_keeps_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = FakeSoundDeviceWorld([sd_device("Example Mic", inputs=1), sd_device("Example Headset")])
    backend = _backend(monkeypatch, world, FakeClock())
    mic, headset = backend.list_devices()
    heard: list[list[float]] = []
    held = backend.open_stream(mic, lambda block, _t: heard.append(block.tolist()))

    world.set_up_again("Example Headset")
    again = backend.open_stream(headset, lambda *_: None)

    assert is_active(again)
    assert is_active(held)
    world.current("Example Mic").callback(np.array([[0.5]], dtype=np.float32), 1, None, None)
    assert heard == [[0.5]]


def test_portaudio_that_failed_to_start_starts_on_the_next_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    mic = backend.list_devices()[0]
    world.init_error = PortAudioError("Error initializing PortAudio")
    with pytest.raises(OSError, match="initializing"):
        backend.list_devices()
    world.init_error = None

    assert backend.list_devices()[0] == mic
    assert is_active(backend.open_stream(mic, lambda *_: None))
