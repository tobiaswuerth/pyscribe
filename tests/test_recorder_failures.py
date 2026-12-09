"""A recording that cannot write stops capturing visibly; Stop keeps what was written."""

from pathlib import Path

import pytest
from fakes import FakeBackend, FakeClock, FullDiskWriter, make_device
from recorder_harness import RATE, recorder_env, track_audio

from pyscribe.audio.recorder import Recorder
from pyscribe.audio.track_writer import GAP_SETTLE_S
from pyscribe.domain.devices import DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


def test_disk_full_stops_recording_visibly_and_stop_still_works(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices
    run_id = recorder.start([mic, out])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()
    session = recorder._session
    assert session is not None
    session.tracks[0].writer.close()
    session.tracks[0].writer = FullDiskWriter()

    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()  # must not raise: the pump thread would die silently
    clock.advance(5.0)
    status = recorder.status()

    assert status.error is not None
    assert "No space left" in status.error
    assert status.lost == frozenset()  # the streams were closed on purpose, nothing was unplugged
    assert status.elapsed_s == pytest.approx(2.0)  # the clock stops where the audio stops
    assert not any(s.active for s in backend.opened)
    with pytest.raises(InvalidTransitionError, match="No space left"):
        recorder.add_device(make_device("Mic C", DeviceKind.INPUT, RATE))
    info = recorder.stop()
    assert info.state is RecordingState.INTERRUPTED
    assert info.duration_s == pytest.approx(2.0)
    # Writing stops everywhere at the first failure; what was written before is kept. A silent
    # loopback track is only filled with silence when audio or Stop comes, so it holds a single
    # frame: the least that makes the file a readable FLAC file.
    assert len(track_audio(store, run_id, info.tracks[1].file)) == 1
    assert store.load_info(run_id) == info
    assert recorder.status().state is RecorderState.IDLE


def test_a_write_failure_after_a_device_was_removed_still_stops_the_others(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])
    clock.advance(1.0)
    recorder.remove_device(mic.id)
    session = recorder._session
    assert session is not None
    session.tracks[1].writer.close()
    session.tracks[1].writer = FullDiskWriter()

    clock.advance(1.0)
    backend.emit(out.id, 1.0, at=clock.now())
    clock.advance(GAP_SETTLE_S)  # audio that begins late waits to see whether it is a burst
    recorder.pump()

    status = recorder.status()
    assert status.error is not None
    assert "No space left" in status.error
    assert not backend.streams[out.id].active
    assert recorder.stop().state is RecordingState.INTERRUPTED


def test_a_track_that_cannot_be_finished_marks_the_recording_interrupted(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    session = recorder._session
    assert session is not None
    session.tracks[0].writer.close()
    session.tracks[0].writer = FullDiskWriter()  # nothing was written: even the stub frame fails

    info = recorder.stop()

    assert info.state is RecordingState.INTERRUPTED
    assert store.load_info(run_id).state is RecordingState.INTERRUPTED
