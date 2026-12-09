"""Devices that take long to open: nobody waits for them, and what opens too late is closed."""

import threading
from pathlib import Path

import pytest
from fakes import FakeBackend, FakeClock, returns_within, wait_until
from recorder_harness import recorder_env

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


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
        session.fail("No space left on device", at=recorder._clock.now())
    release.set()
    pump.join(5)
    assert not pump.is_alive()

    assert not any(s.active for s in backend.opened)
    recorder.stop()
