import logging
import sys
import threading
from pathlib import Path

import pytest
from fake_core import CrashingBackend
from fakes import FakeBackend, FakeClock, make_device
from hang_guards import WAIT_S, guarded, wait_until
from recorder_harness import NOW, RATE

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.recorder import PumpTiming, Recorder
from pyscribe.audio.run_files import RunFiles
from pyscribe.audio.session import LOST_AFTER_S
from pyscribe.domain.devices import DeviceKind, RecorderState
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.storage.runs import RunStore


def _crashing(tmp_path: Path) -> tuple[Recorder, CrashingBackend, FakeClock, RunStore]:
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    backend = CrashingBackend(devices=[mic])
    clock = FakeClock()
    store = RunStore(tmp_path)
    recorder = Recorder(backend, RunFiles(store, wall_clock=lambda: NOW, clock=clock))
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
    wait_until(lambda: len(backend.opened) == 2, what="the second stream to be opened")
    info = recorder.stop()

    assert info.state is RecordingState.COMPLETE
    assert not [t for t in threading.enumerate() if t.name == "recorder"]
    assert recorder.status().state is RecorderState.IDLE


def test_a_pump_that_crashes_stops_the_recording_visibly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    recorder, backend, clock, store = _crashing(tmp_path)
    run_id = recorder.start([backend.devices[0]])

    with caplog.at_level(logging.ERROR, logger="pyscribe.audio.recorder"):
        _lose_the_microphone(backend, clock)
        wait_until(
            lambda: recorder.status().error is not None, what="the recorder to report an error"
        )

    assert recorder.status().error == (
        "Recording stopped unexpectedly: audio driver crashed. Press Stop to keep what was "
        "recorded so far."
    )
    assert [(r.getMessage(), r.exc_info is not None) for r in caplog.records] == [
        ("Recorder pump failed", True)
    ]
    clock.advance(10.0)
    info = recorder.stop()
    assert info.state is RecordingState.INTERRUPTED
    assert info.duration_s == pytest.approx(RECONNECT_EVERY_S + LOST_AFTER_S + 1)
    assert store.load_info(run_id) == info


def test_a_recording_left_running_does_not_keep_python_from_exiting(
    pytester: pytest.Pytester,
) -> None:
    tests = str(Path(__file__).parent)
    script = pytester.makepyfile(
        left_running=f"""
        import sys
        from datetime import UTC, datetime
        from pathlib import Path

        sys.path.insert(0, {tests!r})

        from fakes import FakeBackend, make_device

        from pyscribe.audio.recorder import Recorder
        from pyscribe.audio.run_files import RunFiles
        from pyscribe.domain.devices import DeviceKind
        from pyscribe.storage.runs import RunStore

        mic = make_device("Mic A", DeviceKind.INPUT, 1000)
        backend = FakeBackend(devices=[mic])
        files = RunFiles(RunStore(Path("runs")), wall_clock=lambda: datetime.now(UTC))
        recorder = Recorder(backend, files)
        recorder.start([mic])
        print("left a recording running")
        """
    )

    result = pytester.run(sys.executable, script, timeout=WAIT_S)

    assert result.ret == 0
    result.stdout.fnmatch_lines(["left a recording running"])


def test_a_pump_that_crashes_while_the_recording_is_stopped_leaves_it_stopped(
    tmp_path: Path,
) -> None:
    recorder, backend, clock, store = _crashing(tmp_path)
    run_id = recorder.start([backend.devices[0]])
    stopped: list[RunInfo] = []
    backend.before_crash = lambda: stopped.append(recorder.stop())

    _lose_the_microphone(backend, clock)
    wait_until(lambda: bool(stopped), what="the recording to be stopped")

    assert recorder.status().state is RecorderState.IDLE
    assert stopped[0].state is RecordingState.COMPLETE
    assert store.load_info(run_id) == stopped[0]


def test_a_pump_still_reopening_a_device_does_not_outlive_its_recording(
    tmp_path: Path,
) -> None:
    mic = make_device("Mic A", DeviceKind.INPUT, RATE)
    backend = FakeBackend(devices=[mic])
    clock = FakeClock()
    pump = PumpTiming(join_s=0)
    recorder = Recorder(
        backend, RunFiles(RunStore(tmp_path), wall_clock=lambda: NOW, clock=clock), pump=pump
    )
    recorder.start([mic])
    backend.streams[mic.id].active = False
    backend.slow_open = release = threading.Event()
    clock.advance(RECONNECT_EVERY_S)
    try:
        assert backend.opening.wait(WAIT_S)
        guarded(recorder.stop)
    finally:
        release.set()

    recorder.start([mic])

    def pumps() -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == "recorder"]

    wait_until(lambda: len(pumps()) == 1, what="one pump thread to run")
    recorder.stop()
    wait_until(lambda: not pumps(), what="the pump thread to end")
