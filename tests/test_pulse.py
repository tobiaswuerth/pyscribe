import importlib
import logging
import threading

import numpy as np
import numpy.typing as npt
import pytest
from fake_audio_libs import FakeSource, build_backend, is_active, soundcard_module
from fakes import FakeClock, make_device, wait_until

from pyscribe.audio.backend import AudioBackend, InputStream
from pyscribe.domain.devices import DeviceKind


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
    closed = threading.Event()
    active_after_close: list[bool] = []

    def on_block(_block: object, _t: float) -> None:
        while not streams:  # the stream is registered right after open_stream returns
            threading.Event().wait(0.001)
        streams[0].close()
        active_after_close.append(is_active(streams[0]))  # its reader is still running here
        closed.set()

    streams.append(backend.open_stream(backend.list_devices()[0], on_block))

    assert closed.wait(5)
    assert active_after_close == [False]
    assert sources[0].left.wait(5)
    wait_until(lambda: not streams[0].active)


def test_an_unplugged_device_is_reported_with_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend(monkeypatch, _sources())

    with pytest.raises(OSError, match=r"'Gone Mic' is no longer available\. Refresh"):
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
    backend = _backend(monkeypatch, sources)
    pulse = importlib.import_module("pyscribe.audio.pulse")
    monkeypatch.setattr(pulse, "_OPEN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(pulse, "_CLOSE_TIMEOUT_S", 0.05)

    try:
        with pytest.raises(OSError, match=r"Example Mic did not start within 0 s\."):
            backend.open_stream(backend.list_devices()[0], lambda *_: None)
    finally:
        sources[0].gate.set()

    assert sources[0].left.wait(5)
    assert sources[0].record_calls == []
