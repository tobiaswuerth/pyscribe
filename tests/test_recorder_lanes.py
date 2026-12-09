"""A recording's tracks as lanes of loudness while it records: what each device delivered."""

from pathlib import Path

import pytest
from fakes import FakeBackend, FakeClock
from recorder_harness import recorder_env

from pyscribe.audio.recorder import Recorder
from pyscribe.storage.runs import RunStore

Env = tuple[Recorder, FakeBackend, FakeClock, RunStore]


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return recorder_env(tmp_path)


def _record(env: Env, seconds: int, value: float = 0.5) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    for _ in range(seconds * 10):
        clock.advance(0.1)
        backend.streams[mic.id].emit(0.1, at=clock.now(), value=value)
        recorder.pump()


def test_no_recording_has_no_lanes(env: Env) -> None:
    assert env[0].lanes.now(width=100, span_s=60) == []


def test_each_track_has_a_lane_of_what_it_recorded(env: Env) -> None:
    recorder, backend, _, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])

    _record(env, 2)

    lanes = recorder.lanes.now(width=40, span_s=4)
    assert [(lane.device_id, lane.name) for lane in lanes] == [
        (mic.id, "Mic A"),
        (out.id, "Speakers B"),
    ]
    heard, silent = lanes
    assert len(heard.peaks) == 20  # two of four seconds: half the lane
    assert heard.peaks == pytest.approx([0.5] * 20, abs=1e-3)
    assert max(silent.peaks, default=0.0) == 0.0  # nothing played on the speakers


def test_a_long_recording_is_drawn_whole(env: Env) -> None:
    recorder, backend, _, _ = env
    recorder.start([backend.devices[0]])

    _record(env, 3, value=0.25)

    [lane] = recorder.lanes.now(width=6, span_s=1)
    assert lane.peaks == pytest.approx([0.25] * 6, abs=1e-3)


def test_a_paused_recording_adds_nothing_to_its_lanes(env: Env) -> None:
    recorder, backend, clock, _ = env
    recorder.start([backend.devices[0]])
    _record(env, 1)
    recorder.pause()
    before = recorder.lanes.now(width=100, span_s=10)

    clock.advance(2.0)
    backend.streams[backend.devices[0].id].emit(2.0, at=clock.now())
    recorder.pump()

    assert recorder.lanes.now(width=100, span_s=10) == before


def test_the_lanes_end_with_the_recording(env: Env) -> None:
    recorder, backend, _, _ = env
    recorder.start([backend.devices[0]])
    _record(env, 1)

    recorder.stop()

    assert recorder.lanes.now(width=10, span_s=1) == []
