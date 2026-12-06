import logging
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf
from fake_core import CrashingBackend
from fakes import (
    FakeBackend,
    FakeClock,
    FakeStream,
    FullDiskWriter,
    make_device,
    returns_within,
    wait_until,
)

from pyscribe.audio import recorder as recorder_module
from pyscribe.audio.backend import RECONNECT_EVERY_S, BlockCallback
from pyscribe.audio.recorder import (
    GAP_SETTLE_S,
    LOST_AFTER_S,
    SILENT_AFTER_S,
    PumpTiming,
    Recorder,
)
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo, TrackKind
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
    recorder = Recorder(backend, store, clock=clock, wall_clock=lambda: NOW, pump=None)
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

    audio = _frames(store, run_id, info.tracks[0].file)
    assert np.abs(audio).max() < 0.6
    assert len(audio) == 2000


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


def test_a_start_where_no_device_opens_fails_and_leaves_nothing_behind(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, store = env
    mic, out = backend.devices
    backend.fail_open.update({mic.id, out.id})

    with pytest.raises(OSError, match="busy"):
        recorder.start([mic, out])

    assert recorder.status().state is RecorderState.IDLE
    assert store_is_empty(store)


def test_a_device_that_cannot_be_opened_at_start_is_lost_and_recorded_once_it_opens(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices
    backend.fail_open.add(mic.id)

    run_id = recorder.start([mic, out])  # the headset was unplugged since the last refresh

    status = recorder.status()
    assert status.devices == {mic.id, out.id}
    assert status.lost == {mic.id}
    assert "busy" in status.lost_reasons[mic.id]
    backend.fail_open.clear()
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()
    backend.emit(mic.id, 0.5, at=clock.now())
    recorder.pump()
    assert recorder.status().lost == frozenset()
    info = recorder.stop()
    assert [t.label for t in info.tracks] == ["Mic", "System"]
    assert len(_frames(store, run_id, info.tracks[0].file)) == round(info.duration_s * RATE)


def store_is_empty(store: RunStore) -> bool:
    return not store.root.exists() or not any(store.root.iterdir())


def test_device_that_fails_to_open_mid_recording_leaves_no_track(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices
    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.fail_open.add(out.id)

    with pytest.raises(OSError, match="busy"):
        recorder.add_device(out)

    assert recorder.status().devices == {mic.id}
    backend.fail_open.clear()
    recorder.add_device(out)  # trying again works once the device is free
    clock.advance(1.0)
    info = recorder.stop()
    assert [(t.label, t.file[:2]) for t in info.tracks] == [("Mic", "01"), ("System", "02")]
    files = sorted(p.name for p in store.run_dir(run_id).iterdir())
    assert files == sorted([*(t.file for t in info.tracks), "recording.json"])


def test_microphone_that_stops_delivering_is_reported_lost(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])
    backend.emit(mic.id, 0.5, at=clock.now())
    recorder.pump()
    assert recorder.status().lost == frozenset()

    clock.advance(LOST_AFTER_S + 0.5)  # e.g. the USB headset was unplugged
    recorder.pump()

    # A silent loopback device delivering nothing is normal; a silent microphone is not.
    assert recorder.status().lost == {mic.id}
    backend.emit(mic.id, 0.1, at=clock.now())
    recorder.pump()
    assert recorder.status().lost == frozenset()
    recorder.stop()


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
    assert len(_frames(store, run_id, info.tracks[1].file)) == 1
    assert store.load_info(run_id) == info
    assert recorder.status().state is RecorderState.IDLE


def test_stream_that_died_is_reported_lost(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    out = backend.devices[1]
    recorder.start([out])

    backend.streams[out.id].active = False

    assert recorder.status().lost == {out.id}
    recorder.stop()


def test_a_device_that_comes_back_is_recorded_again_on_the_same_track(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now(), value=0.5)
    recorder.pump()

    backend.streams[mic.id].active = False  # e.g. a headset dongle re-enumerated in a call
    backend.fail_open.add(mic.id)
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()
    assert recorder.status().lost == {mic.id}

    backend.fail_open.discard(mic.id)
    unplugged, attempts = backend.streams[mic.id], len(backend.opened)
    clock.advance(RECONNECT_EVERY_S / 2)
    recorder.pump()
    assert len(backend.opened) == attempts  # too soon after the failed attempt
    clock.advance(RECONNECT_EVERY_S / 2)
    recorder.pump()
    assert backend.streams[mic.id].active  # opened again
    assert unplugged.closed
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now(), value=0.25)
    recorder.pump()
    assert recorder.status().lost == frozenset()  # back once audio arrives
    info = recorder.stop()

    [track] = info.tracks
    frames = _frames(store, run_id, track.file)
    assert len(frames) == round((2.0 + 2 * RECONNECT_EVERY_S) * RATE)
    assert frames[:1000] == pytest.approx(0.5, abs=1e-3)
    assert frames[1000:-1000] == pytest.approx(0.0)  # the gap stays aligned with silence
    assert frames[-1000:] == pytest.approx(0.25, abs=1e-3)


def test_a_microphone_added_mid_recording_is_not_lost_before_its_first_block(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([out])
    clock.advance(LOST_AFTER_S * 3)

    recorder.add_device(mic)

    assert recorder.status().lost == frozenset()
    recorder.stop()


def test_a_device_that_delivers_is_never_opened_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])

    for _ in range(3):
        clock.advance(RECONNECT_EVERY_S)
        backend.emit(mic.id, 0.1, at=clock.now())
        recorder.pump()

    assert len(backend.opened) == 2
    recorder.stop()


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


def test_start_that_cannot_be_saved_reports_why_and_leaves_the_recorder_idle(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, backend, _, store = env
    mic = backend.devices[0]
    monkeypatch.setattr(sf, "SoundFile", lambda *_a, **_k: FullDiskWriter())

    def disk_full(info: RunInfo) -> None:
        del info
        msg = "No space left on device while writing recording.json"
        raise OSError(msg)

    monkeypatch.setattr(store, "save_info", disk_full)

    with pytest.raises(OSError, match=r"recording\.json"):  # the cause, not a clean-up error
        recorder.start([mic])

    assert recorder.status().state is RecorderState.IDLE
    assert not backend.streams[mic.id].active


def _crashing(tmp_path: Path) -> tuple[Recorder, CrashingBackend, FakeClock, RunStore]:
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    backend = CrashingBackend(devices=[mic])
    clock = FakeClock()
    store = RunStore(tmp_path)
    recorder = Recorder(backend, store, clock=clock, wall_clock=lambda: NOW)
    return recorder, backend, clock, store


def _lose_the_microphone(backend: CrashingBackend, clock: FakeClock) -> None:
    backend.armed = True
    clock.advance(RECONNECT_EVERY_S + LOST_AFTER_S + 1)


def test_the_background_loop_reconnects_a_lost_device_until_stop(
    tmp_path: Path,
) -> None:
    recorder, backend, clock, _ = _crashing(tmp_path)
    recorder.start([backend.devices[0]])

    clock.advance(RECONNECT_EVERY_S + LOST_AFTER_S + 1)
    wait_until(lambda: len(backend.opened) == 2)  # nobody called pump: the loop did
    info = recorder.stop()

    assert info.state is RecordingState.COMPLETE
    assert not [t for t in threading.enumerate() if t.name == "recorder"]
    assert recorder.status().state is RecorderState.IDLE


def test_a_pump_that_crashes_stops_the_recording_visibly(
    tmp_path: Path,
) -> None:
    recorder, backend, clock, store = _crashing(tmp_path)
    run_id = recorder.start([backend.devices[0]])

    _lose_the_microphone(backend, clock)
    wait_until(lambda: recorder.status().error is not None)

    error = recorder.status().error
    assert error is not None
    assert "audio driver crashed" in error
    assert "cannot write" not in error  # the disk is fine; the message must not blame it
    info = recorder.stop()
    assert info.state is RecordingState.INTERRUPTED
    assert store.load_info(run_id) == info


def test_a_pump_that_crashes_while_the_recording_is_stopped_leaves_it_stopped(
    tmp_path: Path,
) -> None:
    recorder, backend, clock, store = _crashing(tmp_path)
    run_id = recorder.start([backend.devices[0]])
    stopped: list[RunInfo] = []
    backend.before_crash = lambda: stopped.append(recorder.stop())

    _lose_the_microphone(backend, clock)
    wait_until(lambda: bool(stopped))

    assert recorder.status().state is RecorderState.IDLE
    assert stopped[0].state is RecordingState.COMPLETE
    assert store.load_info(run_id) == stopped[0]


def test_pumping_without_a_recording_does_nothing(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, store = env

    recorder.pump()

    assert recorder.status().state is RecorderState.IDLE
    assert backend.opened == []
    assert store_is_empty(store)


def test_adding_a_device_that_is_already_recording_changes_nothing(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    clock.advance(1.0)

    recorder.add_device(mic)

    assert len(backend.opened) == 1
    info = recorder.stop()
    assert [t.file[:2] for t in info.tracks] == ["01"]


def test_a_track_file_that_cannot_be_created_closes_the_stream_and_removes_the_run(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, backend, _, store = env
    mic = backend.devices[0]

    def refuse(*_args: object, **_options: object) -> None:
        msg = "cannot create the file"
        raise OSError(msg)

    monkeypatch.setattr(sf, "SoundFile", refuse)
    with pytest.raises(OSError, match="cannot create the file"):
        recorder.start([mic])

    assert recorder.status().state is RecorderState.IDLE
    assert not backend.streams[mic.id].active
    assert store_is_empty(store)


def test_a_run_folder_that_cannot_be_removed_is_logged_and_the_start_error_wins(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder, backend, _, store = env

    def stuck(path: Path, *, onexc: Callable[[object, str, BaseException], None]) -> None:
        onexc(os.rmdir, str(path), OSError("folder in use"))

    def unsaved(info: RunInfo) -> None:
        del info
        msg = "recording.json cannot be saved"
        raise OSError(msg)

    monkeypatch.setattr(shutil, "rmtree", stuck)
    monkeypatch.setattr(store, "save_info", unsaved)

    with pytest.raises(OSError, match=r"recording\.json cannot be saved"):
        recorder.start([backend.devices[0]])

    assert any(
        r.levelno == logging.WARNING
        and "Cannot remove" in r.message
        and "folder in use" in r.message
        for r in caplog.records
    )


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


def test_a_stop_that_cannot_save_keeps_the_recording_so_stop_can_be_repeated(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()
    save_info = store.save_info

    def disk_full(info: RunInfo) -> None:
        del info
        msg = "No space left on device"
        raise OSError(msg)

    monkeypatch.setattr(store, "save_info", disk_full)
    with pytest.raises(OSError, match=r"Cannot save recording\.json.*No space left.*Stop again"):
        recorder.stop()

    assert recorder.status().state is RecorderState.RECORDING
    assert store.load_info(run_id).state is RecordingState.RECORDING
    clock.advance(30.0)  # time spent freeing space is not recorded
    monkeypatch.setattr(store, "save_info", save_info)
    info = recorder.stop()

    assert info.state is RecordingState.COMPLETE
    assert info.duration_s == pytest.approx(1.0)
    assert store.load_info(run_id) == info
    assert len(_frames(store, run_id, info.tracks[0].file)) == 1000
    assert recorder.status().state is RecorderState.IDLE


def test_a_reconnect_opens_the_device_as_the_backend_lists_it_now(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    relisted = mic.model_copy(update={"channels": 4})
    backend.devices[0] = relisted
    backend.streams[mic.id].active = False

    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()

    assert backend.streams[mic.id].device == relisted
    recorder.stop()


@pytest.mark.parametrize("listing", ["fails", "forgets the device"])
def test_a_reconnect_falls_back_to_the_known_device_when_it_is_not_listed(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], listing: str
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    if listing == "fails":
        backend.list_error = OSError("the host API is restarting")
    else:
        backend.devices.clear()

    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()

    assert backend.streams[mic.id].device == mic  # the backend decides whether it still opens
    assert recorder.status().error is None
    recorder.stop()


def test_a_device_that_returns_at_another_rate_is_lost_and_the_reason_is_reported(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], caplog: pytest.LogCaptureFixture
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()
    attempts = len(backend.opened)
    backend.devices[0] = mic.model_copy(update={"sample_rate": 2 * RATE})
    backend.streams[mic.id].active = False

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            clock.advance(RECONNECT_EVERY_S)
            recorder.pump()

    status = recorder.status()
    assert status.lost == {mic.id}
    reason = status.lost_reasons[mic.id]
    assert "Mic A" in reason
    assert f"{RATE} Hz" in reason
    assert f"{2 * RATE} Hz" in reason
    assert len(backend.opened) == attempts  # a track cannot change its rate, so no stream is opened
    assert [r.message for r in caplog.records].count(reason) == 1  # said once, not every retry

    backend.devices[0] = mic  # the device is set back to the rate the track has
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()
    assert backend.streams[mic.id].active
    assert recorder.status().lost_reasons == {}
    info = recorder.stop()
    assert len(_frames(store, run_id, info.tracks[0].file)) == round(info.duration_s * RATE)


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
        assert len(_frames(store, run_id, track.file)) == pytest.approx(2000, abs=50)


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


def test_a_listed_device_that_cannot_be_opened_again_says_why_once(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], caplog: pytest.LogCaptureFixture
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    backend.fail_open.add(mic.id)  # as WASAPI refuses a rate the device no longer has

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            clock.advance(RECONNECT_EVERY_S)
            recorder.pump()

    assert (
        "is present but cannot be opened: Device Mic A is busy"
        in (recorder.status().lost_reasons[mic.id])
    )
    assert len(caplog.records) == 1
    recorder.stop()


def test_a_device_that_is_not_listed_any_more_is_just_unplugged(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    backend.fail_open.add(mic.id)
    backend.devices.clear()

    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()

    assert recorder.status().lost == {mic.id}
    assert recorder.status().lost_reasons == {}
    recorder.stop()


def test_status_does_not_wait_for_a_device_that_is_being_reopened(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    unplugged = backend.streams[mic.id]
    unplugged.active = False
    clock.advance(RECONNECT_EVERY_S)
    backend.slow_open = release = threading.Event()
    pump = threading.Thread(target=recorder.pump, daemon=True)
    pump.start()
    try:
        assert backend.opening.wait(5)

        assert returns_within(recorder.status)
        assert recorder.status().lost == {mic.id}
    finally:
        release.set()
        pump.join(5)
        assert not pump.is_alive()

    assert backend.streams[mic.id] is not unplugged
    assert backend.streams[mic.id].active
    assert unplugged.closed
    recorder.stop()


def test_a_device_reopened_while_the_recording_stops_is_closed_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    clock.advance(RECONNECT_EVERY_S)
    backend.slow_open = release = threading.Event()
    pump = threading.Thread(target=recorder.pump, daemon=True)
    pump.start()
    try:
        assert backend.opening.wait(5)
        done: list[object] = []
        stopper = threading.Thread(target=lambda: done.append(recorder.stop()), daemon=True)
        stopper.start()
        stopper.join(2)
        assert not stopper.is_alive()  # Stop does not wait for the open that is in flight
        assert done
    finally:
        release.set()
        pump.join(5)
        assert not pump.is_alive()

    assert not any(s.active for s in backend.opened)


def test_status_does_not_wait_for_a_device_that_is_being_added(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    mic, out = backend.devices
    recorder.start([mic])
    backend.slow_open = release = threading.Event()
    adder = threading.Thread(target=lambda: recorder.add_device(out), daemon=True)
    adder.start()
    try:
        assert backend.opening.wait(5)

        assert returns_within(recorder.status)
        assert recorder.status().devices == {mic.id}
    finally:
        release.set()
        adder.join(5)
        assert not adder.is_alive()

    assert recorder.status().devices == {mic.id, out.id}
    recorder.stop()


def test_a_device_added_while_the_recording_stops_is_closed_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    mic, out = backend.devices
    recorder.start([mic])
    backend.slow_open = release = threading.Event()
    errors: list[BaseException] = []

    def add() -> None:
        try:
            recorder.add_device(out)
        except InvalidTransitionError as error:
            errors.append(error)

    adder = threading.Thread(target=add, daemon=True)
    adder.start()
    try:
        assert backend.opening.wait(5)
        recorder.stop()
    finally:
        release.set()
        adder.join(5)
        assert not adder.is_alive()

    assert len(errors) == 1
    assert not backend.streams[out.id].active


def test_the_same_device_added_twice_at_once_is_recorded_once(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    mic, out = backend.devices
    recorder.start([mic])
    backend.slow_open = release = threading.Event()
    adders = [threading.Thread(target=recorder.add_device, args=(out,), daemon=True) for _ in "ab"]
    for adder in adders:
        adder.start()
    try:
        wait_until(backend.opening.is_set)
    finally:
        release.set()
        for adder in adders:
            adder.join(5)
            assert not adder.is_alive()

    info = recorder.stop()
    assert [t.file[:2] for t in info.tracks] == ["01", "02"]
    assert sum(1 for s in backend.opened if s.active) == 0


def test_status_does_not_wait_for_a_recording_that_is_starting(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    mic = backend.devices[0]
    backend.slow_open = release = threading.Event()
    starter = threading.Thread(target=lambda: recorder.start([mic]), daemon=True)
    starter.start()
    try:
        assert backend.opening.wait(5)

        assert returns_within(recorder.status)
        assert recorder.status().state is RecorderState.IDLE
        with pytest.raises(InvalidTransitionError, match="already running"):
            recorder.start([mic])
        with pytest.raises(InvalidTransitionError, match="No recording"):
            recorder.stop()
    finally:
        release.set()
        starter.join(5)
        assert not starter.is_alive()

    assert recorder.status().state is RecorderState.RECORDING
    recorder.stop()


def test_a_recording_can_start_again_after_the_first_one_ended(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    recorder.stop()

    second = recorder.start([mic])

    assert recorder.status().run_id == second
    assert recorder.status().state is RecorderState.RECORDING
    recorder.stop()


def test_a_recording_can_start_after_a_start_that_failed(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    mic, out = backend.devices
    backend.fail_open.update({mic.id, out.id})
    with pytest.raises(OSError, match="busy"):
        recorder.start([mic, out])
    backend.fail_open.clear()

    recorder.start([mic, out])

    assert recorder.status().devices == {mic.id, out.id}
    recorder.stop()


def test_the_status_can_be_hashed(env: tuple[Recorder, FakeBackend, FakeClock, RunStore]) -> None:
    recorder, backend, _, _ = env
    recorder.start([backend.devices[0]])

    assert isinstance(hash(recorder.status()), int)
    recorder.stop()


def test_a_device_added_mid_recording_is_in_recording_json_before_stop(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, store = env
    mic, out = backend.devices
    run_id = recorder.start([mic])
    assert len(store.load_info(run_id).tracks) == 1

    recorder.add_device(out)

    saved = store.load_info(run_id)
    assert saved.state is RecordingState.RECORDING
    assert [t.label for t in saved.tracks] == ["Mic", "System"]
    recorder.stop()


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

    assert len(_frames(store, run_id, info.tracks[0].file)) == 1000


def _count_frames_written(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Make the recorder's audio files report the size of every write, and return that list."""
    writes: list[int] = []

    class CountingFile(sf.SoundFile):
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
    assert sum(pumped) >= (3600 - recorder_module.QUIET_PAD_LAG_S - 1) * RATE
    assert max(writes) <= (recorder_module.QUIET_PAD_LAG_S + 1) * RATE  # Stop pads only the lag
    assert len(_frames(store, run_id, info.tracks[0].file)) == 3600 * RATE


@dataclass
class _SlowCloseStream(FakeStream):
    """A stream whose device takes seconds to release, as a Pulse or Bluetooth device can."""

    closing: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    def close(self) -> None:
        self.closing.set()
        assert self.release.wait(10), "the test never let the close finish"
        super().close()


@dataclass
class _SlowCloseBackend(FakeBackend):
    closing: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        stream = _SlowCloseStream(device, on_block, closing=self.closing, release=self.release)
        with self.lock:
            self.streams[device.id] = stream
            self.opened.append(stream)
        return stream


def _slow_close_recorder(tmp_path: Path) -> tuple[Recorder, _SlowCloseBackend, FakeClock]:
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    backend = _SlowCloseBackend(devices=[mic])
    clock = FakeClock()
    recorder = Recorder(backend, RunStore(tmp_path), clock=clock, wall_clock=lambda: NOW, pump=None)
    return recorder, backend, clock


def _in_background(function: Callable[[], object]) -> threading.Thread:
    thread = threading.Thread(target=function, daemon=True)
    thread.start()
    return thread


def test_status_does_not_wait_for_stop_to_close_the_streams(tmp_path: Path) -> None:
    recorder, backend, _ = _slow_close_recorder(tmp_path)
    recorder.start(backend.devices)
    stopper = _in_background(recorder.stop)
    try:
        assert backend.closing.wait(5)

        assert returns_within(recorder.status)
        assert recorder.status().state is RecorderState.RECORDING
    finally:
        backend.release.set()
        stopper.join(5)
        assert not stopper.is_alive()

    assert recorder.status().state is RecorderState.IDLE


def test_status_does_not_wait_for_a_removed_device_to_close(tmp_path: Path) -> None:
    recorder, backend, _ = _slow_close_recorder(tmp_path)
    recorder.start(backend.devices)
    remover = _in_background(lambda: recorder.remove_device(backend.devices[0].id))
    try:
        assert backend.closing.wait(5)

        assert returns_within(recorder.status)
    finally:
        backend.release.set()
        remover.join(5)
        assert not remover.is_alive()

    assert recorder.status().devices == frozenset()
    recorder.stop()


def test_a_recording_stopped_while_a_device_is_being_removed_ends_once_and_the_removal_is_a_no_op(
    tmp_path: Path,
) -> None:
    recorder, backend, _ = _slow_close_recorder(tmp_path)
    recorder.start(backend.devices)
    remover = _in_background(lambda: recorder.remove_device(backend.devices[0].id))
    try:
        assert backend.closing.wait(5)

        info = (
            recorder.stop()
        )  # the removal still holds the stream, so this does not close it again
    finally:
        backend.release.set()
        remover.join(5)
        assert not remover.is_alive()

    assert info.state is RecordingState.COMPLETE
    assert recorder.status().state is RecorderState.IDLE


def test_status_does_not_wait_for_the_streams_of_a_recording_that_failed(tmp_path: Path) -> None:
    recorder, backend, clock = _slow_close_recorder(tmp_path)
    mic = backend.devices[0]
    recorder.start([mic])
    session = recorder._session
    assert session is not None
    session.tracks[0].writer.close()
    session.tracks[0].writer = FullDiskWriter()
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    pumper = _in_background(recorder.pump)
    try:
        assert backend.closing.wait(5)

        assert returns_within(recorder.status)
        assert "No space left" in (recorder.status().error or "")
    finally:
        backend.release.set()
        pumper.join(5)
        assert not pumper.is_alive()
    recorder.stop()


def test_stopping_twice_at_once_stops_once_and_refuses_the_other(tmp_path: Path) -> None:
    recorder, backend, _ = _slow_close_recorder(tmp_path)
    recorder.start(backend.devices)
    results: list[object] = []

    def stop() -> None:
        try:
            results.append(recorder.stop())
        except InvalidTransitionError as error:
            results.append(error)

    stoppers = [_in_background(stop), _in_background(stop)]
    try:
        assert backend.closing.wait(5)
    finally:
        backend.release.set()
        for stopper in stoppers:
            stopper.join(5)
            assert not stopper.is_alive()

    assert sorted(type(r).__name__ for r in results) == ["InvalidTransitionError", "RunInfo"]


def test_a_device_cannot_be_added_once_stop_has_begun(tmp_path: Path) -> None:
    recorder, backend, _ = _slow_close_recorder(tmp_path)
    recorder.start(backend.devices)
    stopper = _in_background(recorder.stop)
    try:
        assert backend.closing.wait(5)

        with pytest.raises(InvalidTransitionError, match="No recording"):
            recorder.add_device(make_device("Mic C", DeviceKind.INPUT, RATE))
    finally:
        backend.release.set()
        stopper.join(5)
        assert not stopper.is_alive()


def test_a_pump_still_reopening_a_device_does_not_outlive_its_recording(
    tmp_path: Path,
) -> None:
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    backend = FakeBackend(devices=[mic])
    clock = FakeClock()
    pump = PumpTiming(join_s=0.05)
    recorder = Recorder(backend, RunStore(tmp_path), clock=clock, wall_clock=lambda: NOW, pump=pump)
    recorder.start([mic])
    backend.streams[mic.id].active = False
    backend.slow_open = release = threading.Event()
    clock.advance(RECONNECT_EVERY_S)
    try:
        assert backend.opening.wait(5)  # the loop is inside the reopen
        started = time.monotonic()
        recorder.stop()  # gives up waiting for it
        assert time.monotonic() - started < 2  # after join_s, not the default 5 s
    finally:
        release.set()

    recorder.start([mic])

    def pumps() -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == "recorder"]

    wait_until(lambda: len(pumps()) == 1)
    recorder.stop()
    wait_until(lambda: not pumps())


def _reopen_in_flight(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> tuple[Recorder, FakeBackend, threading.Thread, threading.Event]:
    """Start a pump that reopens the lost microphone and leave its open waiting in the backend."""
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    clock.advance(RECONNECT_EVERY_S)
    backend.slow_open = release = threading.Event()
    pump = threading.Thread(target=recorder.pump, daemon=True)
    pump.start()
    assert backend.opening.wait(5)
    return recorder, backend, pump, release


def test_a_device_reopened_after_it_was_removed_is_closed_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, pump, release = _reopen_in_flight(env)
    recorder.remove_device(backend.devices[0].id)
    release.set()
    pump.join(5)
    assert not pump.is_alive()

    assert not any(s.active for s in backend.opened)
    recorder.stop()


def test_a_device_reopened_after_the_recording_failed_is_closed_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, pump, release = _reopen_in_flight(env)
    session = recorder._session
    assert session is not None
    with recorder._lock:
        recorder._fail(session, "No space left on device")
    release.set()
    pump.join(5)
    assert not pump.is_alive()

    assert not any(s.active for s in backend.opened)
    recorder.stop()
