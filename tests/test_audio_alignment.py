"""Tracks stay on the shared clock, whatever the devices and their callbacks do.

Each scenario plays devices against a fake clock and checks, after Stop, how far every track
is from the clock. "Within the bound" means within BOUND_S: a few tens of milliseconds.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf
from fakes import FakeBackend, FakeClock, make_device

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import AudioDevice, DeviceKind
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.timeline import expected_frames
from pyscribe.storage.runs import RunStore

RATE = 1000  # frames per second keeps the arithmetic readable
BOUND_S = 0.05
BLOCK_FRAMES = 20
WALL = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
MIC = make_device("Mic A", DeviceKind.INPUT, RATE)
OUT = make_device("Speakers B", DeviceKind.OUTPUT, RATE)


@dataclass
class Source:
    """A device producing audio on a clock of its own: `skew` is its error (200e-6 is 200 ppm)."""

    skew: float = 0.0
    producing: bool = True
    delivering: bool = True
    """False while its callback is stalled: the audio is produced and arrives later, in a burst."""
    produced: float = 0.0
    delivered: int = 0


@dataclass
class Rig:
    recorder: Recorder
    backend: FakeBackend
    clock: FakeClock
    store: RunStore
    block_frames: int
    pump_each_block: bool
    sources: dict[str, Source] = field(default_factory=dict[str, Source])

    def run(self, seconds: float, *, step: float = 0.05) -> None:
        """Let `seconds` pass in steps, each delivering what the sources produced, then pump."""
        for _ in range(round(seconds / step)):
            self.clock.advance(step)
            for device_id, source in self.sources.items():
                if source.producing:
                    source.produced += RATE * (1 + source.skew) * step
                    if source.delivering:
                        self._deliver(device_id, source)
            self.recorder.pump()

    def stall(self, device_id: str) -> None:
        self.sources[device_id].delivering = False

    def catch_up(self, device_id: str) -> None:
        """End a stall: everything produced meanwhile arrives at once, stamped now."""
        source = self.sources[device_id]
        source.delivering = True
        self._deliver(device_id, source)

    def lose(self, device_id: str, seconds: float) -> None:
        """Let `seconds` pass in which audio is captured and never delivered."""
        source = self.sources[device_id]
        self.stall(device_id)
        self.run(seconds)
        source.delivered = int(source.produced)
        source.delivering = True

    def _deliver(self, device_id: str, source: Source) -> None:
        stream = self.backend.streams[device_id]
        due = int(source.produced) - source.delivered
        while due > 0 and stream.active:
            frames = min(due, self.block_frames)
            block: npt.NDArray[np.float32] = np.full(frames, 0.5, dtype=np.float32)
            stream.on_block(block, self.clock.now())
            source.delivered += frames
            due -= frames
            if self.pump_each_block:
                self.recorder.pump()


def _rig(
    tmp_path: Path,
    *devices: AudioDevice,
    block_frames: int = BLOCK_FRAMES,
    pump_each_block: bool = False,
) -> Rig:
    backend = FakeBackend(devices=list(devices))
    clock = FakeClock()
    recorder = Recorder(
        backend, RunStore(tmp_path), clock=clock, wall_clock=lambda: WALL, pump=None
    )
    return Rig(recorder, backend, clock, RunStore(tmp_path), block_frames, pump_each_block)


def _audio(rig: Rig, run_id: str, info: RunInfo, index: int) -> npt.NDArray[np.float32]:
    data, rate = sf.read(
        rig.store.folders.run_dir(run_id) / info.tracks[index].file, dtype="float32"
    )
    assert rate == RATE
    return np.asarray(data, dtype=np.float32)


def _assert_on_the_clock(rig: Rig, run_id: str, info: RunInfo) -> None:
    clock_frames = expected_frames(active_seconds=info.duration_s, sample_rate=RATE)
    for index in range(len(info.tracks)):
        length = len(_audio(rig, run_id, info, index))
        assert abs(length - clock_frames) <= BOUND_S * RATE, (index, length, clock_frames)


def _longest_silence(audio: npt.NDArray[np.float32]) -> int:
    """Measure the longest run of zero frames; the test signal never is zero."""
    padded = np.concatenate(([0], (audio == 0).astype(int), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def test_a_stall_followed_by_a_burst_adds_neither_time_nor_silence(tmp_path: Path) -> None:
    rig = _rig(tmp_path, MIC, OUT, pump_each_block=True)
    rig.sources = {MIC.id: Source()}
    run_id = rig.recorder.start([MIC, OUT])

    rig.run(2.0)
    rig.stall(MIC.id)
    rig.run(0.6)  # the callback does not run; the pump keeps going
    rig.catch_up(MIC.id)  # the pump runs after every block of the burst
    rig.run(2.0)
    info = rig.recorder.stop()

    _assert_on_the_clock(rig, run_id, info)
    assert _longest_silence(_audio(rig, run_id, info, 0)) <= 2


def test_a_burst_is_not_mistaken_for_a_gap_however_the_pump_is_timed(tmp_path: Path) -> None:
    rig = _rig(tmp_path, MIC)
    rig.sources = {MIC.id: Source()}
    run_id = rig.recorder.start([MIC])

    rig.run(1.0)
    rig.stall(MIC.id)
    rig.run(0.6)
    rig.catch_up(MIC.id)  # one pump after the whole burst
    rig.run(1.0)
    info = rig.recorder.stop()

    _assert_on_the_clock(rig, run_id, info)
    assert _longest_silence(_audio(rig, run_id, info, 0)) <= 2


def test_a_device_whose_first_block_comes_late_is_padded_to_where_it_began(tmp_path: Path) -> None:
    rig = _rig(tmp_path, MIC, OUT)
    rig.sources = {MIC.id: Source(), OUT.id: Source(producing=False)}
    run_id = rig.recorder.start([MIC, OUT])

    rig.run(0.15)
    rig.sources[OUT.id].producing = True  # it begins to produce 0.15 s after the recording began
    rig.run(2.0)
    info = rig.recorder.stop()

    _assert_on_the_clock(rig, run_id, info)
    leading = _audio(rig, run_id, info, 1)
    assert abs(np.argmax(leading != 0) - 0.15 * RATE) <= 0.02 * RATE


def test_a_steady_callback_delay_within_the_tolerance_is_left_alone(tmp_path: Path) -> None:
    rig = _rig(tmp_path, MIC)
    run_id = rig.recorder.start([MIC])
    stream = rig.backend.streams[MIC.id]
    block: npt.NDArray[np.float32] = np.full(BLOCK_FRAMES, 0.5, dtype=np.float32)

    rig.clock.advance(0.03)  # every callback runs 30 ms after the capture of its block
    for _ in range(100):
        rig.clock.advance(0.02)
        stream.on_block(block, rig.clock.now())
        rig.recorder.pump()
    info = rig.recorder.stop()

    _assert_on_the_clock(rig, run_id, info)
    audio = _audio(rig, run_id, info, 0)
    assert audio[0] != 0  # the 30 ms are not turned into silence before the first block


def test_a_stretch_that_was_lost_for_good_is_filled_with_silence(tmp_path: Path) -> None:
    rig = _rig(tmp_path, MIC)
    rig.sources = {MIC.id: Source()}
    run_id = rig.recorder.start([MIC])

    rig.run(1.0)
    rig.lose(MIC.id, 0.6)
    rig.run(1.0)
    info = rig.recorder.stop()

    _assert_on_the_clock(rig, run_id, info)
    assert abs(_longest_silence(_audio(rig, run_id, info, 0)) - 0.6 * RATE) <= BOUND_S * RATE


def test_a_silent_loopback_is_padded_where_its_audio_resumes(tmp_path: Path) -> None:
    rig = _rig(tmp_path, OUT)
    rig.sources = {OUT.id: Source()}
    run_id = rig.recorder.start([OUT])

    rig.run(1.0)
    rig.sources[OUT.id].producing = False
    rig.run(3.0)  # nothing plays, nothing is delivered
    rig.sources[OUT.id].producing = True
    rig.run(1.0)
    info = rig.recorder.stop()

    _assert_on_the_clock(rig, run_id, info)
    audio = _audio(rig, run_id, info, 0)
    assert abs(_longest_silence(audio) - 3 * RATE) <= BOUND_S * RATE
    assert np.all(audio[: RATE - 60] != 0)


def test_pause_and_resume_keep_the_tracks_on_the_active_clock(tmp_path: Path) -> None:
    rig = _rig(tmp_path, MIC, OUT)
    rig.sources = {MIC.id: Source()}
    run_id = rig.recorder.start([MIC, OUT])

    rig.run(5.0)
    rig.recorder.pause()
    rig.run(3.0)  # the microphone keeps delivering; none of it is kept
    rig.recorder.resume()
    rig.run(5.0)
    info = rig.recorder.stop()

    assert info.duration_s == pytest.approx(10.0)
    _assert_on_the_clock(rig, run_id, info)
    assert _longest_silence(_audio(rig, run_id, info, 0)) <= BOUND_S * RATE


def test_a_device_that_is_lost_and_comes_back_continues_its_track_on_the_clock(
    tmp_path: Path,
) -> None:
    rig = _rig(tmp_path, MIC, OUT)
    rig.sources = {MIC.id: Source()}
    run_id = rig.recorder.start([MIC, OUT])

    rig.run(3.0)
    rig.backend.streams[MIC.id].active = False  # a headset unplugged
    rig.backend.fail_open.add(MIC.id)
    rig.sources[MIC.id].producing = False
    rig.run(10.0)
    rig.backend.fail_open.discard(MIC.id)
    rig.run(RECONNECT_EVERY_S)  # the recorder opens it again
    rig.sources[MIC.id].producing = True
    rig.run(3.0)
    info = rig.recorder.stop()

    _assert_on_the_clock(rig, run_id, info)
    assert _longest_silence(_audio(rig, run_id, info, 0)) >= 10 * RATE


@pytest.mark.parametrize("skew", [200e-6, -200e-6], ids=["fast", "slow"])
def test_a_device_clock_200_ppm_off_stays_within_the_bound_for_two_hours(
    tmp_path: Path, skew: float
) -> None:
    rig = _rig(tmp_path, MIC, OUT, block_frames=RATE)
    rig.sources = {MIC.id: Source(skew=skew), OUT.id: Source()}
    run_id = rig.recorder.start([MIC, OUT])
    session = rig.recorder._session
    assert session is not None

    worst = 0
    for _ in range(7200):
        rig.run(1.0, step=1.0)
        clock_frames = expected_frames(
            active_seconds=session.timeline.active_seconds(at=rig.clock.now()), sample_rate=RATE
        )
        track = session.tracks[0]
        # What is written plus what has arrived and waits for its place.
        head = track.written + sum(len(p.block) for p in track.pending)
        worst = max(worst, abs(clock_frames - head))
    info = rig.recorder.stop()

    assert worst <= BOUND_S * RATE

    assert info.duration_s == pytest.approx(7200.0)
    _assert_on_the_clock(rig, run_id, info)
    assert _longest_silence(_audio(rig, run_id, info, 0)) <= BOUND_S * RATE
