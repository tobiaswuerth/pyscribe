"""What the recorder notices on its own: a speaker that plays nothing, a computer that slept."""

import threading
from pathlib import Path

import pytest
from fakes import FakeBackend, FakeClock
from recorder_harness import recorder_env, track_audio

from pyscribe.audio.recorder import SILENT_AFTER_S, Recorder
from pyscribe.domain.devices import RecorderState
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


def test_a_speaker_that_plays_nothing_for_a_minute_is_reported_silent(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])

    def listen(seconds: int) -> None:
        for _ in range(seconds):
            clock.advance(1.0)
            backend.emit(mic.id, 1.0, at=clock.now())  # a quiet room is not a finding
            recorder.pump()

    listen(int(SILENT_AFTER_S) - 1)
    assert recorder.status().silent == frozenset()

    listen(2)
    assert recorder.status().silent == {out.id}

    recorder.pause()
    assert recorder.status().silent == frozenset()
    recorder.resume()
    backend.emit(out.id, 0.1, at=clock.now())  # something plays
    recorder.pump()
    assert recorder.status().silent == frozenset()
    backend.emit(out.id, 0.1, at=clock.now(), value=0.0)  # digital silence is not sound
    listen(int(SILENT_AFTER_S) + 1)
    assert recorder.status().silent == {out.id}
    recorder.stop()


def test_a_computer_that_slept_during_the_recording_pauses_it_instead_of_recording_the_sleep(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices
    run_id = recorder.start([mic, out])
    for _ in range(10):
        clock.advance(0.1)
        backend.emit(mic.id, 0.1, at=clock.now())
        recorder.pump()

    clock.advance(8 * 3600)  # the lid was closed; this clock kept counting
    recorder.pump()

    status = recorder.status()
    assert status.state is RecorderState.PAUSED
    assert status.elapsed_s == pytest.approx(1.0)
    assert status.notice is not None
    assert "asleep" in status.notice
    recorder.resume()
    assert recorder.status().notice is None
    for _ in range(10):
        clock.advance(0.1)
        backend.emit(mic.id, 0.1, at=clock.now())
        recorder.pump()
    info = recorder.stop()

    assert info.duration_s == pytest.approx(2.0)
    for track in info.tracks:
        assert len(track_audio(store, run_id, track.file)) == pytest.approx(2000, abs=50)


def test_a_stalled_process_whose_devices_kept_delivering_is_not_paused(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])

    for _ in range(600):  # the pump thread starved for a minute; the callbacks did not
        clock.advance(0.1)
        backend.emit(mic.id, 0.1, at=clock.now())
    recorder.pump()

    assert recorder.status().state is RecorderState.RECORDING
    assert recorder.status().elapsed_s == pytest.approx(60.0)
    recorder.stop()


def test_a_slow_start_is_not_taken_for_a_sleep(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    backend.slow_open = release = threading.Event()
    starter = threading.Thread(target=lambda: recorder.start([mic]), daemon=True)
    starter.start()
    assert backend.opening.wait(5)
    clock.advance(60.0)  # a permission prompt that took a minute
    release.set()
    starter.join(5)
    assert not starter.is_alive()

    recorder.pump()

    assert recorder.status().state is RecorderState.RECORDING
    recorder.stop()
