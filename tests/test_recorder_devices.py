"""Adding and removing devices while a recording runs."""

from pathlib import Path

import numpy as np
import pytest
from fakes import FakeBackend, FakeClock
from recorder_harness import recorder_env, track_audio

from pyscribe.audio.recorder import Recorder
from pyscribe.audio.session import LOST_AFTER_S
from pyscribe.domain.runs import RecordingState
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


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

    out_audio = track_audio(store, run_id, info.tracks[1].file)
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
    assert len(track_audio(store, run_id, info.tracks[0].file)) == 1000
    assert len(track_audio(store, run_id, info.tracks[1].file)) == 2000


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
    files = sorted(p.name for p in store.folders.run_dir(run_id).iterdir())
    assert files == sorted([*(t.file for t in info.tracks), "recording.json"])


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
