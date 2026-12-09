"""A headset that Windows set up again (for a call, after a KVM switch) is captured again."""

import logging
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fake_audio_libs import STEREO, is_active
from fakes import FakeClock, threads_end
from wasapi_harness import LOOPBACK, MIC, headset, wasapi_backend

from pyscribe.audio.backend import RECONNECT_EVERY_S, AudioBackend, InputStream
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.restarting import RESTART_WAIT_MAX_S
from pyscribe.domain.devices import AudioDevice
from pyscribe.storage.runs import RunStore


def test_a_device_that_windows_set_up_again_opens_while_other_streams_keep_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    backend = wasapi_backend(monkeypatch, world, FakeClock())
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
    world = headset()
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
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
    world = headset()
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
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
    world = headset()
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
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
