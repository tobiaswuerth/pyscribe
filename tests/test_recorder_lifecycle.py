"""Starting and stopping a recording, its status, and starts and stops that fail."""

import logging
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import soundfile as sf
from fakes import FakeBackend, FakeClock, FullDiskWriter
from recorder_harness import recorder_env, track_audio

from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


def test_invalid_actions_are_rejected(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env

    with pytest.raises(InvalidTransitionError, match=r"^No recording is running\.$"):
        recorder.pause()
    with pytest.raises(InvalidTransitionError, match=r"^No recording is running\.$"):
        recorder.stop()
    with pytest.raises(ValueError, match=r"^Select at least one device to record\.$"):
        recorder.start([])
    recorder.start([backend.devices[0]])
    with pytest.raises(InvalidTransitionError, match=r"^A recording is already running\.$"):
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


def store_is_empty(store: RunStore) -> bool:
    return not store.folders.root.exists() or not any(store.folders.root.iterdir())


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


def test_pumping_without_a_recording_does_nothing(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, store = env

    recorder.pump()

    assert recorder.status().state is RecorderState.IDLE
    assert backend.opened == []
    assert store_is_empty(store)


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
    saving = (
        "Cannot save recording.json (No space left on device). The audio files are complete: free "
        "up space on the save drive or reconnect it, then press Stop again."
    )
    with pytest.raises(OSError, match=f"^{re.escape(saving)}$"):
        recorder.stop()

    assert recorder.status().state is RecorderState.RECORDING
    assert store.load_info(run_id).state is RecordingState.RECORDING
    clock.advance(30.0)  # time spent freeing space is not recorded
    monkeypatch.setattr(store, "save_info", save_info)
    info = recorder.stop()

    assert info.state is RecordingState.COMPLETE
    assert info.duration_s == pytest.approx(1.0)
    assert store.load_info(run_id) == info
    assert len(track_audio(store, run_id, info.tracks[0].file)) == 1000
    assert recorder.status().state is RecorderState.IDLE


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
