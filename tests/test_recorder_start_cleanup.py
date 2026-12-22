import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import override

import pytest
from fake_services import SwitchStore
from fakes import FakeBackend, FakeClock, FakeStream, make_device
from recorder_harness import NOW, RATE

from pyscribe.audio.backend import BlockCallback
from pyscribe.audio.recorder import PumpTiming, Recorder
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState


class _ClockFailingAt(FakeClock):
    def __init__(self, failing_read: int) -> None:
        super().__init__()
        self.reads = 0
        self.failing_read = failing_read

    @override
    def now(self) -> float:
        self.reads += 1
        if self.reads == self.failing_read:
            msg = "the clock failed"
            raise RuntimeError(msg)
        return super().now()


def _recorder(tmp_path: Path, clock: FakeClock, backend: FakeBackend) -> tuple[Recorder, Path]:
    store = SwitchStore(tmp_path / "runs")
    recorder = Recorder(backend, RunFiles(store, wall_clock=lambda: NOW, clock=clock), pump=None)
    return recorder, store.folders.root


def _devices() -> list[AudioDevice]:
    return [
        make_device("Mic A", DeviceKind.INPUT, RATE),
        make_device("Mic B", DeviceKind.INPUT, RATE),
    ]


def test_a_start_that_fails_at_any_step_leaves_no_run_behind(tmp_path: Path) -> None:
    counting = _ClockFailingAt(0)
    counted, _ = _recorder(tmp_path / "counted", counting, FakeBackend(devices=_devices()))
    counted.start(_devices())
    reads = counting.reads
    counted.stop()
    assert reads > 0

    for failing_read in range(1, reads + 1):
        backend = FakeBackend(devices=_devices())
        recorder, root = _recorder(
            tmp_path / str(failing_read), _ClockFailingAt(failing_read), backend
        )

        with pytest.raises(RuntimeError, match="the clock failed"):
            recorder.start(backend.devices)

        assert not root.exists() or list(root.iterdir()) == [], failing_read
        assert not any(stream.active for stream in backend.opened)
        assert recorder.status().state is RecorderState.IDLE


@dataclass
class _StuckStream(FakeStream):
    @override
    def close(self) -> None:
        super().close()
        msg = "the device does not let go"
        raise OSError(msg)


@dataclass
class _StuckBackend(FakeBackend):
    @override
    def new_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        return _StuckStream(device, on_block)


def test_a_stream_that_fails_to_close_after_a_failed_start_still_lets_the_run_go(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    backend = _StuckBackend(devices=_devices())
    store = SwitchStore(tmp_path / "runs")
    files = RunFiles(store, wall_clock=lambda: NOW, clock=FakeClock())
    recorder = Recorder(backend, files, pump=None)
    store.switches.save_info_error = OSError("recording.json cannot be saved")

    with caplog.at_level(logging.ERROR), pytest.raises(OSError, match=r"recording\.json"):
        recorder.start(backend.devices)

    assert list(store.folders.root.iterdir()) == []
    assert all(stream.closed for stream in backend.opened)
    assert caplog.text.count("the device does not let go") == 2


def test_a_recording_whose_pump_cannot_start_is_undone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = FakeBackend(devices=_devices())
    store = SwitchStore(tmp_path / "runs")
    files = RunFiles(store, wall_clock=lambda: NOW, clock=FakeClock())
    recorder = Recorder(backend, files, pump=PumpTiming())
    real_start = threading.Thread.start

    def refuse_the_pump(thread: threading.Thread) -> None:
        if thread.name == "recorder":
            msg = "can't start new thread"
            raise RuntimeError(msg)
        real_start(thread)

    with monkeypatch.context() as threads:
        threads.setattr(threading.Thread, "start", refuse_the_pump)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            recorder.start(backend.devices)

    assert recorder.status().state is RecorderState.IDLE
    assert not store.folders.root.exists() or list(store.folders.root.iterdir()) == []
    assert not any(stream.active for stream in backend.opened)
    recorder.start(backend.devices)
    recorder.stop()
