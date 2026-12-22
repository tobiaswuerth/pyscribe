import logging

import numpy as np
import pytest
from fake_audio_libs import (
    STEREO,
    FakeCatapWorld,
    FakeSoundDeviceWorld,
    FakeTapBuffer,
    FakeTapFormat,
    is_active,
    load_adapter,
    one_hot,
)
from fake_portaudio import sd_device
from fakes import FakeClock, make_device
from hang_guards import threads_end, wait_until

from pyscribe.audio.backend import AudioBackend
from pyscribe.domain.devices import DeviceKind


def _speakers() -> FakeSoundDeviceWorld:
    return FakeSoundDeviceWorld(
        [
            sd_device("Example Mic", inputs=1),
            sd_device("Fixture Speaker", inputs=0, outputs=2, rate=48_000.0),
            sd_device("Mono Fixture Speaker", inputs=0, outputs=1, rate=44_100.0),
        ]
    )


def _backend(
    monkeypatch: pytest.MonkeyPatch,
    tap: FakeCatapWorld,
    clock: FakeClock,
    sounddevice: FakeSoundDeviceWorld | None = None,
    start_timeout_s: float | None = None,
) -> AudioBackend:
    sounddevice = sounddevice or _speakers()
    libraries = {"catap": tap.module, "sounddevice": sounddevice.module}
    options = {} if start_timeout_s is None else {"start_timeout_s": start_timeout_s}
    adapter = load_adapter(monkeypatch, "coretap", libraries)
    backend: AudioBackend = adapter.CoreAudioTapBackend(clock, **options)
    return backend


def test_only_devices_with_outputs_are_listed_as_speakers(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend(monkeypatch, FakeCatapWorld(), FakeClock())

    devices = backend.list_devices()

    assert [(d.id, d.kind, d.sample_rate, d.channels) for d in devices] == [
        ("output:Fixture Speaker", DeviceKind.OUTPUT, 48_000, 2),
        ("output:Mono Fixture Speaker", DeviceKind.OUTPUT, 44_100, 1),
    ]


def test_two_speakers_with_one_name_are_told_apart_and_opened_by_the_name_macos_knows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    twins = [
        sd_device("USB Headset", inputs=0, outputs=2, rate=48_000.0),
        sd_device("USB Headset", inputs=0, outputs=1, rate=16_000.0),
    ]
    tap = FakeCatapWorld()
    backend = _backend(monkeypatch, tap, FakeClock(), FakeSoundDeviceWorld(twins))

    first, second = backend.list_devices()
    assert [(d.id, d.sample_rate) for d in (first, second)] == [
        ("output:USB Headset", 48_000),
        ("output:USB Headset (2)", 16_000),
    ]
    backend.open_stream(second, lambda *_: None)
    assert tap.recorded == ["USB Headset"]


def test_a_speaker_that_is_not_listed_any_more_is_asked_for_by_its_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tap, world = FakeCatapWorld(), _speakers()
    backend = _backend(monkeypatch, tap, FakeClock(), world)
    speaker = backend.list_devices()[0]
    world.devices.clear()
    world.view.clear()
    assert backend.list_devices() == []

    backend.open_stream(speaker, lambda *_: None)

    assert tap.recorded == ["Fixture Speaker"]


def test_a_tap_delivers_mono_blocks_stamped_by_the_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    tap = FakeCatapWorld()
    clock = FakeClock()
    backend = _backend(monkeypatch, tap, clock)
    blocks: list[tuple[list[float], float]] = []

    stream = backend.open_stream(
        backend.list_devices()[0], lambda block, t: blocks.append((block.tolist(), t))
    )
    tap.sessions[0].on_buffer(FakeTapBuffer(STEREO, FakeTapFormat()))

    assert tap.recorded == ["Fixture Speaker"]
    assert blocks == [([0.5, 0.25], clock.now())]
    assert is_active(stream)


@pytest.mark.parametrize(
    "fmt",
    [FakeTapFormat(is_float=False), FakeTapFormat(bits=16)],
)
def test_a_buffer_in_an_unexpected_format_is_dropped_and_reported_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, fmt: FakeTapFormat
) -> None:
    tap = FakeCatapWorld()
    backend = _backend(monkeypatch, tap, FakeClock())
    blocks: list[object] = []
    stream = backend.open_stream(backend.list_devices()[0], lambda block, _t: blocks.append(block))

    with caplog.at_level(logging.ERROR):
        tap.sessions[0].on_buffer(FakeTapBuffer(STEREO, fmt))
        tap.sessions[0].on_buffer(FakeTapBuffer(STEREO, fmt))

    assert blocks == []
    assert [r.getMessage() for r in caplog.records] == [
        f"Fixture Speaker delivers an unexpected format: {fmt}"
    ]
    assert not is_active(stream)  # so the recorder shows the device as lost and reopens it


def test_a_tap_reopened_after_a_format_change_follows_the_rate_the_device_has_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tap, world = FakeCatapWorld(), _speakers()
    backend = _backend(monkeypatch, tap, FakeClock(), world)
    blocks: list[list[float]] = []
    device = backend.list_devices()[0]

    world.devices[1]["default_samplerate"] = 44_100.0  # the speakers were switched to 44.1 kHz
    [now] = [d for d in backend.list_devices() if d.name == device.name]
    backend.open_stream(now, lambda block, _t: blocks.append(block.tolist()))
    tap.sessions[0].on_buffer(FakeTapBuffer(STEREO, FakeTapFormat(rate=44_100.0)))

    assert now.sample_rate == 44_100
    assert blocks == [[0.5, 0.25]]


def _long_buffer(rate: float, frames: int = 960) -> FakeTapBuffer:
    return FakeTapBuffer(np.full((frames, 2), 0.25, dtype=np.float32), FakeTapFormat(rate=rate))


def test_a_tap_whose_device_changed_rate_keeps_delivering_at_the_rate_of_its_track(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tap = FakeCatapWorld()
    backend = _backend(monkeypatch, tap, FakeClock())
    blocks: list[int] = []
    stream = backend.open_stream(
        backend.list_devices()[0], lambda block, _t: blocks.append(len(block))
    )
    on_buffer = tap.sessions[0].on_buffer

    with caplog.at_level(logging.WARNING):
        on_buffer(_long_buffer(48_000.0))
        on_buffer(_long_buffer(24_000.0))  # a headset dropped to its call profile
        on_buffer(_long_buffer(24_000.0))
        on_buffer(_long_buffer(48_000.0))
        on_buffer(_long_buffer(48_000.0))

    assert is_active(stream)  # not lost, so there is no reopening every two seconds
    assert sum(blocks[1:3]) == pytest.approx(2 * 960 * 2, abs=2)
    assert blocks[0] == blocks[3] == blocks[4] == 960
    assert [r.getMessage() for r in caplog.records] == [
        "Fixture Speaker now runs at 24000 Hz; its track keeps 48000 Hz, so the audio is converted"
    ]


@pytest.mark.parametrize("failure", ["fail_record", "fail_start"])
def test_a_tap_that_cannot_start_is_an_os_error_naming_the_device(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    tap = FakeCatapWorld()
    backend = _backend(monkeypatch, tap, FakeClock())
    setattr(tap, failure, True)

    with pytest.raises(OSError, match=r"Cannot record what Fixture Speaker plays: "):
        backend.open_stream(make_device("Fixture Speaker", DeviceKind.OUTPUT), lambda *_: None)


def test_a_speaker_macos_cannot_tell_from_another_says_to_rename_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ["USB Headset", "USB Headset", "Desk Speaker"]
    world = FakeSoundDeviceWorld(
        [sd_device(name, inputs=0, outputs=2, rate=48_000.0) for name in names]
    )
    tap = FakeCatapWorld()
    backend = _backend(monkeypatch, tap, FakeClock(), world)
    first, second, other = backend.list_devices()
    tap.fail_record = True

    said = []
    for device in (first, second, other):
        with pytest.raises(OSError, match=r"^Cannot record what ") as refused:
            backend.open_stream(device, lambda *_: None)
        said.append(str(refused.value))

    advice = (
        "several speakers are named USB Headset. Give each a name of its own in the Audio MIDI "
        "Setup of macOS (no such device)."
    )
    assert said == [
        f"Cannot record what USB Headset plays: {advice}",
        f"Cannot record what USB Headset (2) plays: {advice}",
        "Cannot record what Desk Speaker plays: no such device",
    ]


def test_a_tap_is_active_until_it_fails_or_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    tap = FakeCatapWorld()
    backend = _backend(monkeypatch, tap, FakeClock())
    device = backend.list_devices()[0]

    failing = backend.open_stream(device, lambda *_: None)
    tap.sessions[0].capture_failed = True
    assert not is_active(failing)

    closed = backend.open_stream(device, lambda *_: None)
    assert is_active(closed)
    closed.close()
    assert not is_active(closed)

    stopped = backend.open_stream(device, lambda *_: None)
    tap.sessions[2].recording = False
    assert not is_active(stopped)

    vanished = backend.open_stream(device, lambda *_: None)
    tap.fail_active = True
    assert not is_active(vanished)


def test_closing_a_tap_twice_destroys_it_once_and_never_raises(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tap = FakeCatapWorld()
    backend = _backend(monkeypatch, tap, FakeClock())
    stream = backend.open_stream(backend.list_devices()[0], lambda *_: None)
    tap.fail_close = True

    stream.close()
    stream.close()

    assert tap.sessions[0].close_calls == 1
    assert [r.getMessage() for r in caplog.records] == ["Audio stream did not shut cleanly"]


def _waiting_for_permission(monkeypatch: pytest.MonkeyPatch, tap: FakeCatapWorld) -> None:
    """Open a tap while macOS asks for System Audio Recording and nobody answers yet."""
    tap.start_gate.clear()
    backend = _backend(monkeypatch, tap, FakeClock(), start_timeout_s=0)

    with pytest.raises(OSError, match=r"Fixture Speaker.*Screen & System Audio Recording"):
        backend.open_stream(backend.list_devices()[0], lambda *_: None)


def test_a_tap_allowed_after_pyscribe_gave_up_is_closed_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tap = FakeCatapWorld()
    _waiting_for_permission(monkeypatch, tap)

    tap.start_gate.set()

    wait_until(
        lambda: tap.sessions[0].close_calls == 1, what="the capture session to be closed once"
    )
    assert tap.sessions[0].is_recording


def test_a_tap_denied_after_pyscribe_gave_up_is_only_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tap = FakeCatapWorld()

    with caplog.at_level(logging.ERROR), threads_end():
        _waiting_for_permission(monkeypatch, tap)
        tap.fail_start = True
        tap.start_gate.set()

    assert [r.getMessage() for r in caplog.records] == [
        "The Core Audio tap for Fixture Speaker did not start"
    ]
    assert tap.sessions[0].close_calls == 0


def test_a_signal_on_one_output_channel_of_an_interface_is_not_recorded_quieter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal = [0.5, -0.25, 0.125]
    tap = FakeCatapWorld()
    world = FakeSoundDeviceWorld(
        [sd_device("Example Interface", inputs=0, outputs=8, rate=48_000.0)]
    )
    backend = _backend(monkeypatch, tap, FakeClock(), world)
    blocks: list[list[float]] = []
    backend.open_stream(backend.list_devices()[0], lambda block, _t: blocks.append(block.tolist()))

    tap.sessions[0].on_buffer(FakeTapBuffer(one_hot(8, 6, signal), FakeTapFormat(channels=8)))

    assert blocks == [pytest.approx(signal)]


def test_a_failure_of_the_audio_library_while_listing_is_an_os_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _speakers()
    backend = _backend(monkeypatch, FakeCatapWorld(), FakeClock(), world)
    world.error = RuntimeError("PortAudio is not initialised")

    with pytest.raises(OSError, match=r"^Cannot list the audio devices: PortAudio") as listing:
        backend.list_devices()

    assert listing.value.__cause__ is world.error
