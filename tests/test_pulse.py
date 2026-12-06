import logging
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from fake_audio_libs import (
    FakeSource,
    SoundServer,
    build_backend,
    is_active,
    load_adapter,
    soundcard_module,
)
from fakes import WAIT_S, FakeClock, make_device, wait_until

from pyscribe.audio.backend import RECONNECT_EVERY_S, AudioBackend, InputStream
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.runs import RecordingState
from pyscribe.storage.runs import RunStore


def _sources() -> list[FakeSource]:
    return [
        FakeSource("Example Mic", channels=1),
        FakeSource("Monitor of Fixture Speaker", channels=2, isloopback=True),
    ]


def _backend(
    monkeypatch: pytest.MonkeyPatch, sources: list[FakeSource], clock: FakeClock | None = None
) -> AudioBackend:
    libraries = {"soundcard": soundcard_module(sources)}
    return build_backend(
        monkeypatch, "pulse", "PulseBackend", libraries, *([clock] if clock else [])
    )


def test_microphones_and_monitors_are_listed_at_the_server_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend(monkeypatch, _sources())

    devices = backend.list_devices()

    assert [(d.id, d.kind, d.sample_rate, d.channels) for d in devices] == [
        ("input:Example Mic", DeviceKind.INPUT, 48_000, 1),
        ("output:Fixture Speaker", DeviceKind.OUTPUT, 48_000, 2),
    ]


def test_two_sources_with_the_same_name_are_two_devices_that_open_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = [FakeSource("USB Mic", channels=1), FakeSource("USB Mic", channels=1)]
    backend = _backend(monkeypatch, sources)

    first, second = backend.list_devices()
    stream = backend.open_stream(second, lambda *_: None)
    wait_until(lambda: bool(sources[1].recorder_args))
    stream.close()

    assert (first.id, second.id) == ("input:USB Mic", "input:USB Mic (2)")
    assert sources[0].recorder_args == {}  # the first one was left alone


def test_a_stream_delivers_mono_blocks_until_it_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    sources = _sources()
    clock = FakeClock()
    backend = _backend(monkeypatch, sources, clock)
    blocks: list[tuple[list[float], float]] = []
    got = threading.Event()

    def on_block(block: npt.NDArray[np.float32], t: float) -> None:
        blocks.append((block[:2].tolist(), t))
        got.set()

    stream = backend.open_stream(backend.list_devices()[1], on_block)
    assert got.wait(5)
    assert is_active(stream)
    stream.close()

    assert not is_active(stream)
    assert sources[1].left.is_set()  # close waits for the reader to leave the sound server
    assert blocks[0] == ([0.5, 0.5], clock.now())
    assert sources[1].recorder_args == {"samplerate": 48_000, "channels": 2, "blocksize": 960}
    assert set(sources[1].record_calls) == {960}
    stream.close()  # idempotent once the thread is gone


def test_a_stream_can_be_closed_from_its_own_block_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources()
    backend = _backend(monkeypatch, sources)
    streams: list[InputStream] = []
    registered, closed = threading.Event(), threading.Event()
    active_after_close: list[bool] = []

    def on_block(_block: object, _t: float) -> None:
        # The stream is registered right after open_stream returns.
        assert registered.wait(WAIT_S), "the stream was never registered"
        streams[0].close()
        active_after_close.append(is_active(streams[0]))  # its reader is still running here
        closed.set()

    streams.append(backend.open_stream(backend.list_devices()[0], on_block))
    registered.set()

    assert closed.wait(5)
    assert active_after_close == [False]
    assert sources[0].left.wait(5)
    wait_until(lambda: not streams[0].active)


def test_an_unplugged_device_is_reported_with_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend(monkeypatch, _sources())

    with pytest.raises(OSError, match=r"^Audio device 'Gone Mic' is no longer available\. Refresh"):
        backend.open_stream(make_device("Gone Mic"), lambda *_: None)


def test_a_sound_server_failure_while_opening_is_an_os_error_naming_the_device(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sources = _sources()
    sources[0].fail_open = True
    backend = _backend(monkeypatch, sources)

    with caplog.at_level(logging.ERROR), pytest.raises(OSError, match=r"^Example Mic: pulse"):
        backend.open_stream(backend.list_devices()[0], lambda *_: None)

    assert [r.getMessage() for r in caplog.records] == ["Recording from Example Mic stopped"]


def test_a_device_that_never_opens_times_out_and_is_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources()
    sources[0].gate.clear()
    pulse = load_adapter(monkeypatch, "pulse", {"soundcard": soundcard_module(sources)})
    backend = pulse.PulseBackend(timeouts=pulse.PulseTimeouts(open_s=0.05, close_s=0.05))
    started = time.monotonic()

    try:
        with pytest.raises(OSError, match=r"Example Mic did not start within 0 s\."):
            backend.open_stream(backend.list_devices()[0], lambda *_: None)
        assert time.monotonic() - started < 2  # waited the given timeouts, not the default 5 + 3 s
    finally:
        sources[0].gate.set()

    assert sources[0].left.wait(5)
    assert sources[0].record_calls == []


def test_a_microphone_on_one_input_of_an_interface_is_not_recorded_quieter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interface = FakeSource("Example Interface", channels=8)
    interface.hot_channel = 5
    backend = _backend(monkeypatch, [interface])
    got = threading.Event()
    levels: list[float] = []

    def on_block(block: npt.NDArray[np.float32], _t: float) -> None:
        levels.append(float(block[0]))
        got.set()

    stream = backend.open_stream(backend.list_devices()[0], on_block)
    assert got.wait(5)
    stream.close()

    assert levels[0] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "error", [RuntimeError("pulse connection refused"), AssertionError("pa_context_get_state")]
)
def test_a_sound_server_that_restarts_makes_listing_and_opening_fail_as_os_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    server = SoundServer(_sources())
    backend = build_backend(monkeypatch, "pulse", "PulseBackend", {"soundcard": server.module})
    device = backend.list_devices()[0]
    server.error = error

    with pytest.raises(OSError, match=r"^Cannot list the audio devices: ") as listing:
        backend.list_devices()
    with pytest.raises(OSError, match=r"^Cannot open 'Example Mic': ") as opening:
        backend.open_stream(device, lambda *_: None)

    assert listing.value.__cause__ is error
    assert opening.value.__cause__ is error


def test_a_sound_server_restart_loses_one_track_not_the_recording(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sources = [FakeSource("Example Mic", channels=1), FakeSource("Other Mic", channels=1)]
    server = SoundServer(sources)
    clock = FakeClock()
    backend = build_backend(
        monkeypatch, "pulse", "PulseBackend", {"soundcard": server.module}, clock
    )
    recorder = Recorder(
        backend,
        RunStore(tmp_path),
        clock=clock,
        wall_clock=lambda: datetime(2026, 11, 26, tzinfo=UTC),
        pump=None,
    )
    mic, other = backend.list_devices()
    recorder.start([mic, other])

    sources[0].fail_read = True  # the connection to the sound server dropped
    server.error = RuntimeError("pulse connection refused")  # and it is still restarting
    wait_until(lambda: recorder.status().lost == {mic.id})
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()

    status = recorder.status()
    assert status.error is None  # the recording goes on
    assert status.lost == {mic.id}
    assert other.id in status.devices

    sources[0].fail_read = False
    server.error = None
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()  # the server is back: the microphone's track continues
    wait_until(lambda: recorder.status().lost == frozenset())
    assert recorder.stop().state is RecordingState.COMPLETE
