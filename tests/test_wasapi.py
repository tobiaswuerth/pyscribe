import itertools
import logging
import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from fake_audio_libs import (
    FakePyAudioWorld,
    assert_unplugged_device_is_refused,
    build_backend,
    is_active,
    one_hot,
    wasapi_device,
)
from fakes import (
    WAIT_S,
    FakeClock,
    frequent_thread_switches,
    make_device,
    returns_within,
    threads_end,
)

from pyscribe.audio.backend import RECONNECT_EVERY_S, AudioBackend, InputStream
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.restarting import RESTART_WAIT_MAX_S, RESTART_WAIT_S
from pyscribe.domain.devices import AudioDevice, DeviceKind
from pyscribe.storage.runs import RunStore

MIC = "Headset Mic"
LOOPBACK = "Headset Speaker [Loopback]"
"""The two endpoints Windows sets up again when a call app switches a headset to calls."""
STEREO = np.array([[0.5, 0.5], [0.25, 0.25]], dtype=np.float32)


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
    stereo = np.array([[0.5, 0.5], [0.25, 0.25]], dtype=np.float32)

    results = [callback(stereo.tobytes(), 2, None, 0), callback(None, 2, None, 0)]

    assert results == [(None, 0), (None, 0)]
    assert blocks == [([0.5, 0.25], clock.now())]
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


def test_a_microphone_on_one_input_of_an_interface_is_not_recorded_quieter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal = [0.5, -0.25, 0.125]
    world = FakePyAudioWorld([wasapi_device("Example Interface", inputs=8)])
    backend = _backend(monkeypatch, world, FakeClock())
    blocks: list[list[float]] = []
    backend.open_stream(backend.list_devices()[0], lambda block, _t: blocks.append(block.tolist()))

    world.streams[0].callback(one_hot(8, 5, signal).tobytes(), len(signal), None, 0)

    assert blocks == [pytest.approx(signal)]


@pytest.mark.parametrize("error", [RuntimeError("host API gone"), KeyError("hostApi")])
def test_any_failure_of_the_audio_library_is_an_os_error_naming_what_failed(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    world = _world()
    backend = _backend(monkeypatch, world, FakeClock())
    world.error = error

    with pytest.raises(OSError, match=r"^Cannot list the audio devices: .*") as listing:
        backend.list_devices()
    with pytest.raises(OSError, match=r"^Cannot open 'Example Mic': .*") as opening:
        backend.open_stream(make_device("Example Mic"), lambda *_: None)

    assert listing.value.__cause__ is error
    assert opening.value.__cause__ is error


def _headset() -> FakePyAudioWorld:
    return FakePyAudioWorld(
        [
            wasapi_device(MIC, inputs=2),
            wasapi_device(LOOPBACK, loopback=True, inputs=2),
            wasapi_device("Headset Speaker", inputs=0),
        ]
    )


def test_a_device_that_windows_set_up_again_opens_while_other_streams_keep_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    backend = _backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    heard: list[list[float]] = []
    playing = backend.open_stream(speaker, lambda block, _t: heard.append(block.tolist()))
    first = backend.open_stream(mic, lambda *_: None)

    world.set_up_again(MIC)
    assert not is_active(first)
    again = backend.open_stream(mic, lambda *_: None)

    assert is_active(again)
    assert is_active(playing)
    world.current(LOOPBACK).callback(STEREO.tobytes(), 2, None, 0)
    assert heard == [[0.5, 0.25]]  # the speaker's stream still reaches whoever opened it


def test_the_meters_of_a_headset_that_a_call_app_set_up_again_come_back_without_a_refresh(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    world = _headset()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    monitor = LevelMonitor(backend, clock)
    monitor.watch(backend.list_devices())

    world.set_up_again(MIC)
    world.set_up_again(LOOPBACK)
    clock.advance(RECONNECT_EVERY_S)
    with caplog.at_level(logging.WARNING), threads_end():
        monitor.revive()

    assert monitor.problems() == {}
    assert caplog.records == []  # no "Cannot meter ... Unanticipated host error"
    world.current(MIC).callback(STEREO.tobytes(), 2, None, 0)
    assert monitor.levels()[f"input:{MIC}"] > 0
    monitor.close()


def test_a_recording_keeps_a_headset_that_a_call_app_set_up_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _headset()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    store = RunStore(tmp_path)
    now = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
    recorder = Recorder(backend, store, clock=clock, wall_clock=lambda: now, pump=None)
    recorder.start(backend.list_devices())

    world.set_up_again(MIC)
    world.set_up_again(LOOPBACK)
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()
    world.current(MIC).callback(STEREO.tobytes(), 2, None, 0)
    recorder.pump()

    status = recorder.status()
    assert status.lost == frozenset()
    assert status.lost_reasons == {}
    recorder.stop()


def _retry_until_open(
    backend: AudioBackend, device: AudioDevice, clock: FakeClock, *, within_s: float
) -> InputStream:
    """Open the device as the recorder and the meters retry it, every RECONNECT_EVERY_S."""
    waited = 0.0
    while True:
        with suppress(OSError):
            return backend.open_stream(device, lambda *_: None)
        assert waited < within_s, f"{device.name} did not open within {within_s} s"
        clock.advance(RECONNECT_EVERY_S)
        waited += RECONNECT_EVERY_S


def test_a_microphone_that_a_kvm_switch_brings_back_opens_again_without_a_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)

    away = world.unplug(MIC)
    for _ in range(150):  # five minutes on the other computer
        with pytest.raises(OSError, match="no longer available"):
            backend.open_stream(mic, lambda *_: None)
        clock.advance(RECONNECT_EVERY_S)
    world.plug(away)

    again = _retry_until_open(backend, mic, clock, within_s=RESTART_WAIT_MAX_S)
    assert is_active(again)
    assert is_active(playing)


def test_a_device_that_never_opens_restarts_portaudio_ever_more_rarely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    world.refused.add(MIC)  # held by another app, say
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    backend.open_stream(speaker, lambda *_: None)  # a restart interrupts it every time

    restarted_at: list[float] = []
    for _ in range(60):  # two minutes of retries
        starts = len(world.instances)
        with pytest.raises(OSError, match="Unanticipated host error"):
            backend.open_stream(mic, lambda *_: None)
        if len(world.instances) > starts:
            restarted_at.append(clock.now())
        clock.advance(RECONNECT_EVERY_S)

    gaps = [later - earlier for earlier, later in itertools.pairwise(restarted_at)]
    longest = RESTART_WAIT_MAX_S
    assert gaps == [
        RESTART_WAIT_S,
        2 * RESTART_WAIT_S,
        4 * RESTART_WAIT_S,
        longest,
        longest,
        longest,
    ]


def test_once_a_restart_opens_the_device_the_waits_start_short_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    world.refused.add(MIC)
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    backend.open_stream(speaker, lambda *_: None)
    for _ in range(4):  # each restart in vain makes the next wait longer, up to the longest
        with pytest.raises(OSError, match="Unanticipated host error"):
            backend.open_stream(mic, lambda *_: None)
        clock.advance(RESTART_WAIT_MAX_S)
    world.refused.clear()
    world.set_up_again(MIC)
    backend.open_stream(mic, lambda *_: None)  # opens after a restart

    world.refused.add(MIC)
    world.set_up_again(MIC)
    with pytest.raises(OSError, match="Unanticipated host error"):
        backend.open_stream(mic, lambda *_: None)
    clock.advance(RESTART_WAIT_S)
    starts = len(world.instances)
    with pytest.raises(OSError, match="Unanticipated host error"):
        backend.open_stream(mic, lambda *_: None)

    assert len(world.instances) == starts + 1  # after the first wait again, not the longest


def test_a_restart_opens_again_only_the_streams_still_held(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _headset()
    backend = _backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    closed = backend.open_stream(speaker, lambda *_: None)
    closed.close()
    held = backend.open_stream(mic, lambda *_: None)

    world.set_up_again(MIC)
    backend.open_stream(mic, lambda *_: None)

    assert [s.device for s in world.streams if not s.closed] == [MIC, MIC]
    assert is_active(held)
    assert not is_active(closed)
    closed.close()  # still harmless


def test_a_stream_whose_device_is_gone_after_a_restart_is_left_to_its_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    backend = _backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    away = world.unplug(LOOPBACK)

    world.set_up_again(MIC)
    backend.open_stream(mic, lambda *_: None)

    assert not is_active(playing)  # its holder sees it gone and opens it again later
    world.plug(away)
    assert is_active(backend.open_stream(speaker, lambda *_: None))
    playing.close()


def test_a_restart_that_fails_leaves_every_stream_to_its_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    world.set_up_again(MIC)
    world.start_error = OSError(-9996, "Invalid device")

    with pytest.raises(OSError, match="Invalid device"):
        backend.open_stream(mic, lambda *_: None)

    assert not is_active(playing)
    world.start_error = None
    clock.advance(RESTART_WAIT_S)
    assert is_active(backend.open_stream(mic, lambda *_: None))
    assert is_active(backend.open_stream(speaker, lambda *_: None))


def test_a_stream_being_opened_again_by_a_restart_counts_as_active_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    backend = _backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    world.set_up_again(MIC)
    world.may_start.clear()
    world.starting.clear()

    with threads_end():
        opener = threading.Thread(target=backend.open_stream, args=(mic, lambda *_: None))
        opener.start()
        try:
            assert world.starting.wait(WAIT_S)
            # Its holder neither waits for the restart nor takes it for gone and reopens it.
            assert returns_within(lambda: is_active(playing))
            assert is_active(playing)
        finally:
            world.may_start.set()

    assert is_active(playing)


def test_restarts_while_holders_poll_open_and_close_streams_leave_nothing_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    backend = _backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    errors: list[BaseException] = []
    stop = threading.Event()

    def keep(action: Callable[[], object]) -> None:
        while not stop.is_set():
            try:
                action()
            except (OSError, KeyError, AssertionError) as error:  # what misuse of the fake raises
                errors.append(error)
                return

    def churn() -> None:
        backend.open_stream(speaker, lambda *_: None).close()

    with frequent_thread_switches(), threads_end():
        helpers = [
            threading.Thread(target=keep, args=(lambda: playing.active,)),
            threading.Thread(target=keep, args=(churn,)),
        ]
        for helper in helpers:
            helper.start()
        try:
            for _ in range(200):
                world.set_up_again(MIC)
                backend.open_stream(mic, lambda *_: None).close()  # each one restarts PortAudio
        finally:
            stop.set()

    playing.close()
    assert errors == []
    assert len(world.instances) > 200
    assert all(s.closed for s in world.streams)


def _back_at(rate: float, world: FakePyAudioWorld, name: str) -> None:
    """Have a device come back running at another rate, as a headset in its call mode does."""
    away = world.unplug(name)
    world.plug({**away, "defaultSampleRate": rate})


def test_a_device_that_came_back_at_another_rate_is_left_to_its_holder_by_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    backend = _backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    held = backend.open_stream(mic, lambda *_: None)
    backend.open_stream(speaker, lambda *_: None)

    _back_at(16_000.0, world, MIC)
    world.set_up_again(LOOPBACK)
    backend.open_stream(speaker, lambda *_: None)  # restarts PortAudio

    assert not is_active(held)  # not opened again at 48 kHz: its holder decides what to do
    assert all(s.device != MIC for s in world.streams if not s.closed)


def test_a_device_described_otherwise_than_it_is_listed_now_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _headset()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    backend.open_stream(speaker, lambda *_: None)

    _back_at(16_000.0, world, MIC)
    with pytest.raises(OSError, match=r"now runs at 16000 Hz with 2 channels\. Refresh"):
        backend.open_stream(mic, lambda *_: None)  # found out by a restart
    clock.advance(RESTART_WAIT_MAX_S)
    starts = len(world.instances)
    with pytest.raises(OSError, match="now runs at 16000 Hz"):
        backend.open_stream(mic, lambda *_: None)

    assert len(world.instances) == starts  # no restart: it cannot change what the caller asked for
    (now,) = (d for d in backend.list_devices() if d.id == mic.id)
    assert is_active(backend.open_stream(now, lambda *_: None))


def test_a_recording_reports_a_headset_that_came_back_at_another_rate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world = _headset()
    clock = FakeClock()
    backend = _backend(monkeypatch, world, clock)
    now = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
    recorder = Recorder(backend, RunStore(tmp_path), clock=clock, wall_clock=lambda: now, pump=None)
    recorder.start(backend.list_devices())

    _back_at(16_000.0, world, MIC)
    world.set_up_again(LOOPBACK)
    for _ in range(2):
        clock.advance(RECONNECT_EVERY_S)
        recorder.pump()

    status = recorder.status()
    assert status.lost == {f"input:{MIC}"}
    assert "now runs at 16000 Hz" in status.lost_reasons[f"input:{MIC}"]
    assert all(s.device != MIC for s in world.streams if not s.closed)  # none at the old rate
    recorder.stop()
