"""A disk that stops answering (a network drive, a sleeping USB disk) must not freeze the window."""

import threading
from pathlib import Path

from fakes import FakeBackend, FakeClock
from hang_guards import WAIT_S, guarded, joined, threads_end, wait_released
from recorder_harness import recorder_env

from pyscribe.audio import recorder as recorder_module
from pyscribe.audio.backend import Block
from pyscribe.audio.recorder import Recorder, RecorderStatus
from pyscribe.audio.run_files import open_flac
from pyscribe.audio.session import TrackFile
from pyscribe.domain.devices import RecorderState


class _StuckFile:
    def __init__(self, file: TrackFile, disk: "StuckDisk") -> None:
        self._file = file
        self._disk = disk

    def write(self, data: Block) -> None:
        if self._disk.stuck:
            self._disk.waiting.set()
            wait_released(self._disk.answers, "the test never let the disk answer")
        self._file.write(data)

    def close(self) -> None:
        self._file.close()


class StuckDisk:
    """Opens track files as PyScribe does; once stuck, a write waits until the disk answers."""

    def __init__(self) -> None:
        self.stuck = False
        self.waiting = threading.Event()
        self.answers = threading.Event()

    def __call__(self, path: Path, sample_rate: int) -> TrackFile:
        return _StuckFile(open_flac(path, sample_rate), self)


def _status_while_a_write_is_stuck(
    recorder: Recorder, backend: FakeBackend, clock: FakeClock, disk: StuckDisk
) -> RecorderStatus:
    mic, _out = backend.devices
    with threads_end():
        disk.stuck = True
        clock.advance(1.0)
        backend.emit(mic.id, 1.0, at=clock.now())
        pump = threading.Thread(target=recorder.pump, name="stuck pump")
        pump.start()
        try:
            assert disk.waiting.wait(WAIT_S)
            during: RecorderStatus = guarded(recorder.status)
        finally:
            disk.answers.set()
        joined(pump)
    return during


def test_the_status_answers_while_a_write_waits_for_the_disk(tmp_path: Path) -> None:
    disk = StuckDisk()
    recorder, backend, clock, _store = recorder_env(tmp_path, disk)
    mic, _out = backend.devices
    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()
    before = recorder.status()

    during = _status_while_a_write_is_stuck(recorder, backend, clock, disk)

    assert during.run_id == run_id
    assert during.state is RecorderState.RECORDING
    assert during.elapsed_s == before.elapsed_s
    assert during.notice == recorder_module.DISK_STUCK
    after = recorder.status()
    assert after.notice is None
    assert after.elapsed_s > before.elapsed_s


def test_a_recording_never_asked_about_shows_as_recording_while_the_disk_is_stuck(
    tmp_path: Path,
) -> None:
    disk = StuckDisk()
    recorder, backend, clock, _store = recorder_env(tmp_path, disk)
    mic, _out = backend.devices
    run_id = recorder.start([mic])

    during = _status_while_a_write_is_stuck(recorder, backend, clock, disk)

    assert during.state is RecorderState.RECORDING
    assert during.run_id == run_id
    assert during.notice == recorder_module.DISK_STUCK


def test_a_recording_on_a_disk_that_answers_has_no_disk_notice(tmp_path: Path) -> None:
    recorder, backend, clock, _store = recorder_env(tmp_path, StuckDisk())
    mic, _out = backend.devices
    recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()

    assert recorder.status().notice is None


def test_an_idle_recorder_says_it_is_idle_while_nothing_was_ever_recorded(tmp_path: Path) -> None:
    recorder, _backend, _clock, _store = recorder_env(tmp_path, StuckDisk())

    assert recorder.status() == RecorderStatus(state=RecorderState.IDLE)
