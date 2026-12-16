import threading
from pathlib import Path

import pytest
from fakes import FakeBackend, FakeClock, SwitchDisk
from hang_guards import WAIT_S, guarded, wait_until
from recorder_harness import recorder_env

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


def _reopen_in_flight(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> tuple[Recorder, FakeBackend, threading.Thread, threading.Event]:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    clock.advance(RECONNECT_EVERY_S)
    backend.slow_open = release = threading.Event()
    pump = threading.Thread(target=recorder.pump, daemon=True)
    pump.start()
    assert backend.opening.wait(WAIT_S)
    return recorder, backend, pump, release


def test_status_does_not_wait_for_a_device_that_is_being_reopened(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, pump, release = _reopen_in_flight(env)
    mic = backend.devices[0]
    unplugged = backend.streams[mic.id]
    try:
        guarded(recorder.status)
        assert recorder.status().lost == {mic.id}
    finally:
        release.set()
        pump.join(WAIT_S)
        assert not pump.is_alive()

    assert backend.streams[mic.id] is not unplugged
    assert backend.streams[mic.id].active
    assert unplugged.closed
    recorder.stop()


def test_a_device_reopened_while_the_recording_stops_is_closed_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, pump, release = _reopen_in_flight(env)
    try:
        done: list[object] = []
        stopper = threading.Thread(target=lambda: done.append(recorder.stop()), daemon=True)
        stopper.start()
        stopper.join(WAIT_S)
        assert not stopper.is_alive()
        assert done
    finally:
        release.set()
        pump.join(WAIT_S)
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
        assert backend.opening.wait(WAIT_S)

        guarded(recorder.status)
        assert recorder.status().devices == {mic.id}
    finally:
        release.set()
        adder.join(WAIT_S)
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
        assert backend.opening.wait(WAIT_S)
        recorder.stop()
    finally:
        release.set()
        adder.join(WAIT_S)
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
            adder.join(WAIT_S)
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
        assert backend.opening.wait(WAIT_S)

        guarded(recorder.status)
        assert recorder.status().state is RecorderState.IDLE
        with pytest.raises(InvalidTransitionError, match="already running"):
            recorder.start([mic])
        with pytest.raises(InvalidTransitionError, match="No recording"):
            recorder.stop()
    finally:
        release.set()
        starter.join(WAIT_S)
        assert not starter.is_alive()

    assert recorder.status().state is RecorderState.RECORDING
    recorder.stop()


def test_a_device_reopened_after_it_was_removed_is_closed_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, pump, release = _reopen_in_flight(env)
    recorder.remove_device(backend.devices[0].id)
    release.set()
    pump.join(WAIT_S)
    assert not pump.is_alive()

    assert not any(s.active for s in backend.opened)
    recorder.stop()


def test_a_device_reopened_after_the_recording_failed_is_closed_again(tmp_path: Path) -> None:
    disk = SwitchDisk()
    recorder, backend, clock, _ = recorder_env(tmp_path, disk)
    mic, out = backend.devices
    recorder.start([mic, out])
    backend.streams[mic.id].active = False
    clock.advance(RECONNECT_EVERY_S)
    backend.slow_open = release = threading.Event()
    pump = threading.Thread(target=recorder.pump, daemon=True)
    pump.start()
    assert backend.opening.wait(WAIT_S)
    backend.emit(out.id, 1.0, at=clock.now())
    recorder.pump()
    disk.files[1].fill()
    clock.advance(1.0)
    backend.emit(out.id, 1.0, at=clock.now())
    recorder.pump()
    assert "No space left" in (recorder.status().error or "")
    release.set()
    pump.join(WAIT_S)
    assert not pump.is_alive()

    assert not any(s.active for s in backend.opened)
    recorder.stop()
