"""Each device's audio lands in a track of its own, aligned on the recording's clock."""

from pathlib import Path
from typing import override

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf
from fakes import FakeBackend, FakeClock
from recorder_harness import RATE, recorder_env, track_audio

from pyscribe.audio.recorder import Recorder
from pyscribe.audio.track_writer import QUIET_PAD_LAG_S
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.runs import RecordingState, TrackKind
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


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
    mic_audio = track_audio(store, run_id, info.tracks[0].file)
    out_audio = track_audio(store, run_id, info.tracks[1].file)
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

    audio = track_audio(store, run_id, info.tracks[0].file)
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

    audio = track_audio(store, run_id, info.tracks[0].file)
    assert info.duration_s == pytest.approx(2.0)
    assert len(audio) == 2000
    assert np.abs(audio).max() < 0.6


def test_audio_captured_during_a_pause_shorter_than_the_tolerance_is_dropped_too(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]

    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now(), value=0.25)
    recorder.pump()
    recorder.pause()
    clock.advance(0.03)
    backend.emit(mic.id, 0.03, at=clock.now(), value=0.9)  # captured while paused
    recorder.pump()
    recorder.resume()
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now(), value=0.5)
    info = recorder.stop()

    audio = track_audio(store, run_id, info.tracks[0].file)
    assert np.abs(audio).max() < 0.6
    assert len(audio) == 2000


def test_loud_input_is_clipped_not_wrapped(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    out = backend.devices[1]

    run_id = recorder.start([out])
    clock.advance(0.1)
    backend.streams[out.id].emit(0.1, at=clock.now(), value=1.7)
    info = recorder.stop()

    audio = track_audio(store, run_id, info.tracks[0].file)
    assert audio.min() > 0.99


def test_a_gap_of_a_single_frame_is_padded(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    clock.advance(0.999)
    backend.emit(mic.id, 0.999, at=clock.now())
    recorder.pump()
    clock.advance(0.001)

    info = recorder.stop()

    assert len(track_audio(store, run_id, info.tracks[0].file)) == 1000


def _count_frames_written(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Make the recorder's audio files report the size of every write, and return that list."""
    writes: list[int] = []

    class CountingFile(sf.SoundFile):
        @override
        def write(self, data: npt.ArrayLike) -> None:
            writes.append(len(np.asarray(data)))
            super().write(data)

    monkeypatch.setattr(sf, "SoundFile", CountingFile)
    return writes


def test_a_speaker_that_stays_silent_for_hours_is_padded_a_little_at_a_time(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, backend, clock, store = env
    out = backend.devices[1]
    writes = _count_frames_written(monkeypatch)
    run_id = recorder.start([out])

    for _ in range(3600):  # one hour of nothing playing, pumped once a second
        clock.advance(1.0)
        recorder.pump()

    pumped = list(writes)
    info = recorder.stop()

    assert max(pumped) <= RATE * 1.5  # no pump writes more than the time since the last
    assert sum(pumped) >= (3600 - QUIET_PAD_LAG_S - 1) * RATE
    assert max(writes) <= (QUIET_PAD_LAG_S + 1) * RATE  # Stop pads only the lag
    assert len(track_audio(store, run_id, info.tracks[0].file)) == 3600 * RATE
