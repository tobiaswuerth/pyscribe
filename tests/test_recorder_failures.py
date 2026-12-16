from datetime import UTC, datetime
from pathlib import Path
from typing import override

import pytest
from fakes import FakeBackend, FakeClock, FakeStream, FullDiskWriter, SwitchDisk, make_device
from recorder_harness import RATE, recorder_env, track_audio

from pyscribe.audio.recorder import Recorder
from pyscribe.audio.session import Inbox, Session, Track
from pyscribe.audio.track_writer import GAP_SETTLE_S, TrackWriter
from pyscribe.domain.devices import DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, TrackInfo, TrackKind
from pyscribe.domain.timeline import Timeline
from pyscribe.storage.runs import RunStore


@pytest.fixture
def disk() -> SwitchDisk:
    return SwitchDisk()


@pytest.fixture
def env(tmp_path: Path, disk: SwitchDisk) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path, disk)


def test_disk_full_stops_recording_visibly_and_stop_still_works(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], disk: SwitchDisk
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices
    run_id = recorder.start([mic, out])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()
    disk.files[0].fill()

    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()
    clock.advance(5.0)
    status = recorder.status()

    assert status.error is not None
    assert "No space left" in status.error
    assert status.lost == frozenset()
    assert status.elapsed_s == pytest.approx(2.0)
    assert not any(s.active for s in backend.opened)
    with pytest.raises(InvalidTransitionError, match="No space left"):
        recorder.add_device(make_device("Mic C", DeviceKind.INPUT, RATE))
    with pytest.raises(InvalidTransitionError, match="No space left"):
        recorder.pause()
    with pytest.raises(InvalidTransitionError, match="No space left"):
        recorder.resume()
    assert recorder.status().state is RecorderState.RECORDING
    info = recorder.stop()
    assert info.state is RecordingState.INTERRUPTED
    assert info.duration_s == pytest.approx(2.0)
    # A silent loopback track is only filled with silence when audio or Stop comes, so it holds a
    # single frame: the least that makes the file a readable FLAC file.
    assert len(track_audio(store, run_id, info.tracks[1].file)) == 1
    assert store.load_info(run_id) == info
    assert recorder.status().state is RecorderState.IDLE


def test_a_write_failure_after_a_device_was_removed_still_stops_the_others(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], disk: SwitchDisk
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])
    clock.advance(1.0)
    recorder.remove_device(mic.id)
    disk.files[1].fill()

    clock.advance(1.0)
    backend.emit(out.id, 1.0, at=clock.now())
    clock.advance(GAP_SETTLE_S)
    recorder.pump()

    status = recorder.status()
    assert status.error is not None
    assert "No space left" in status.error
    assert not backend.streams[out.id].active
    assert recorder.stop().state is RecordingState.INTERRUPTED


def test_a_track_that_cannot_be_finished_marks_the_recording_interrupted(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], disk: SwitchDisk
) -> None:
    recorder, backend, _, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    disk.files[0].fill()

    info = recorder.stop()

    assert info.state is RecordingState.INTERRUPTED
    assert store.load_info(run_id).state is RecordingState.INTERRUPTED


NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)


class _FailingLastFrame(FullDiskWriter):
    def __init__(self) -> None:
        self.closed = False

    @override
    def close(self) -> None:
        self.closed = True


def test_a_track_whose_last_frame_cannot_be_written_still_lets_go_of_its_file(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    mic = make_device("Mic")
    info = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=1000
    )
    writer = _FailingLastFrame()
    track = Track(mic, info, writer, Inbox(), FakeStream(mic, lambda *_: None), clock.now())
    session = Session("run", tmp_path, NOW, Timeline(started_at=clock.now()), tracks=[track])

    TrackWriter(clock).close_track(session, track, at=clock.now())

    assert writer.closed
    assert session.failure is not None
    assert "cannot write the audio files (No space left on device)" in session.failure
