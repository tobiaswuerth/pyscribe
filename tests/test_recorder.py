from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeBackend, FakeClock, make_device

from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, TrackKind
from pyscribe.storage.runs import RunStore

RATE = 1000  # frames per second keeps the arithmetic readable
NOW = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    out = make_device("Speakers B", DeviceKind.OUTPUT, RATE)
    backend = FakeBackend(devices=[mic, out])
    clock = FakeClock()
    store = RunStore(tmp_path)
    recorder = Recorder(backend, store, clock=clock, wall_clock=lambda: NOW, run_loop=False)
    return recorder, backend, clock, store


def _frames(store: RunStore, run_id: str, file: str) -> np.ndarray:
    data, rate = sf.read(store.run_dir(run_id) / file, dtype="float32")
    assert rate == RATE
    return data


def test_records_each_device_to_its_own_aligned_track(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices

    run_id = recorder.start([mic, out])
    for _ in range(10):
        clock.advance(0.1)
        backend.streams[mic.id].emit(0.1, at=clock.now())
        recorder.pump()
    # The loopback device delivered nothing (nothing was playing).
    info = recorder.stop()

    assert info.state is RecordingState.COMPLETE
    assert info.duration_s == pytest.approx(1.0)
    assert [t.label for t in info.tracks] == ["Mic", "System"]
    assert [t.kind for t in info.tracks] == [TrackKind.INPUT, TrackKind.OUTPUT]
    mic_audio = _frames(store, run_id, info.tracks[0].file)
    out_audio = _frames(store, run_id, info.tracks[1].file)
    assert len(mic_audio) == len(out_audio) == 1000
    assert np.allclose(mic_audio, 0.5, atol=1e-3)
    assert not out_audio.any()
    assert store.load_info(run_id) == info


def test_silent_gap_in_the_middle_is_padded(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    out = backend.devices[1]

    run_id = recorder.start([out])
    clock.advance(0.5)
    backend.streams[out.id].emit(0.5, at=clock.now())
    recorder.pump()
    clock.advance(1.0)  # nothing played for a second
    recorder.pump()
    clock.advance(0.5)
    backend.streams[out.id].emit(0.5, at=clock.now())
    info = recorder.stop()

    audio = _frames(store, run_id, info.tracks[0].file)
    assert len(audio) == 2000
    assert np.allclose(audio[:500], 0.5, atol=1e-3)
    assert not audio[500:1500].any()
    assert np.allclose(audio[1500:], 0.5, atol=1e-3)


def test_pause_excludes_audio_and_time(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]

    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.streams[mic.id].emit(1.0, at=clock.now(), value=0.25)
    recorder.pump()
    recorder.pause()
    assert recorder.status().state is RecorderState.PAUSED
    clock.advance(5.0)
    backend.streams[mic.id].emit(1.0, at=clock.now(), value=0.9)  # captured while paused
    recorder.pump()
    recorder.resume()
    clock.advance(1.0)
    backend.streams[mic.id].emit(1.0, at=clock.now(), value=0.5)
    info = recorder.stop()

    audio = _frames(store, run_id, info.tracks[0].file)
    assert info.duration_s == pytest.approx(2.0)
    assert len(audio) == 2000
    assert np.abs(audio).max() < 0.6


def test_device_added_mid_recording_starts_with_silence(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices

    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.streams[mic.id].emit(1.0, at=clock.now())
    recorder.pump()
    recorder.add_device(out)
    clock.advance(1.0)
    backend.streams[mic.id].emit(1.0, at=clock.now())
    backend.streams[out.id].emit(1.0, at=clock.now(), value=0.3)
    info = recorder.stop()

    out_audio = _frames(store, run_id, info.tracks[1].file)
    assert len(out_audio) == 2000
    assert not out_audio[:1000].any()
    assert np.allclose(out_audio[1000:], 0.3, atol=1e-3)


def test_device_removed_mid_recording_keeps_its_track(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices

    run_id = recorder.start([mic, out])
    clock.advance(1.0)
    backend.streams[mic.id].emit(1.0, at=clock.now())
    recorder.pump()
    recorder.remove_device(mic.id)
    assert not backend.streams[mic.id].active
    clock.advance(1.0)
    info = recorder.stop()

    assert len(info.tracks) == 2
    assert len(_frames(store, run_id, info.tracks[0].file)) == 1000
    assert len(_frames(store, run_id, info.tracks[1].file)) == 2000


def test_readding_a_device_reuses_its_label(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]

    recorder.start([mic])
    recorder.remove_device(mic.id)
    clock.advance(0.5)
    recorder.add_device(mic)
    info = recorder.stop()

    assert [t.label for t in info.tracks] == ["Mic", "Mic"]
    assert len({t.file for t in info.tracks}) == 2


def test_loud_input_is_clipped_not_wrapped(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    out = backend.devices[1]

    run_id = recorder.start([out])
    clock.advance(0.1)
    backend.streams[out.id].emit(0.1, at=clock.now(), value=1.7)
    info = recorder.stop()

    audio = _frames(store, run_id, info.tracks[0].file)
    assert audio.min() > 0.99


def test_invalid_actions_are_rejected(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env

    with pytest.raises(InvalidTransitionError):
        recorder.pause()
    with pytest.raises(InvalidTransitionError):
        recorder.stop()
    with pytest.raises(ValueError, match="at least one device"):
        recorder.start([])
    recorder.start([backend.devices[0]])
    with pytest.raises(InvalidTransitionError):
        recorder.start([backend.devices[0]])
    recorder.stop()


def test_failed_open_closes_streams_already_opened(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    mic, out = backend.devices
    backend.fail_open.add(out.id)

    with pytest.raises(OSError, match="busy"):
        recorder.start([mic, out])

    assert recorder.status().state is RecorderState.IDLE
    assert not backend.streams[mic.id].active


def test_status_while_recording(env: tuple[Recorder, FakeBackend, FakeClock, RunStore]) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]

    run_id = recorder.start([mic])
    clock.advance(2.5)
    status = recorder.status()

    assert status.state is RecorderState.RECORDING
    assert status.run_id == run_id
    assert status.elapsed_s == pytest.approx(2.5)
    assert status.devices == frozenset({mic.id})
    recorder.stop()
    assert recorder.status().state is RecorderState.IDLE
