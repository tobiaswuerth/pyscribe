"""A device that comes back at another rate than its holder opened it at."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fake_audio_libs import FakePyAudioWorld, is_active
from fakes import FakeClock
from wasapi_harness import LOOPBACK, MIC, headset, wasapi_backend

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.restarting import RESTART_WAIT_MAX_S
from pyscribe.storage.runs import RunStore


def _back_at(rate: float, world: FakePyAudioWorld, name: str) -> None:
    """Have a device come back running at another rate, as a headset in its call mode does."""
    away = world.unplug(name)
    world.plug({**away, "defaultSampleRate": rate})


def test_a_device_that_came_back_at_another_rate_is_left_to_its_holder_by_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    backend = wasapi_backend(monkeypatch, world, FakeClock())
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
    world = headset()
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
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
    world = headset()
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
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
