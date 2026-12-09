"""Devices that take long to close: status does not wait, and Stop and removal do not clash."""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import pytest
from fakes import FakeBackend, FakeClock, FakeStream, FullDiskWriter, make_device, returns_within
from recorder_harness import NOW, RATE

from pyscribe.audio.backend import BlockCallback
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState
from pyscribe.storage.runs import RunStore


@dataclass
class _SlowCloseStream(FakeStream):
    """A stream whose device takes seconds to release, as a Pulse or Bluetooth device can."""

    closing: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    @override
    def close(self) -> None:
        self.closing.set()
        assert self.release.wait(10), "the test never let the close finish"
        super().close()


@dataclass
class _SlowCloseBackend(FakeBackend):
    closing: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    @override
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

        # The removal still holds the stream, so this does not close it again.
        info = recorder.stop()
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
