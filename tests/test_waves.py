from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from controller_harness import recorded_run, running_controller, transcribed_run
from fakes import FakeClock, make_old
from hypothesis import example, given
from hypothesis import strategies as st
from wave_harness import SHAPE, CountingReader, playback_with, sounding_run, wave_file

from pyscribe.audio.peaks import packed, unpacked
from pyscribe.audio.playback import playback_envelope
from pyscribe.engine.audio_io import HaltedError
from pyscribe.ui.control.controller import AppController

_QUIETEST = float(np.finfo(np.float32).smallest_subnormal)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_the_player_and_the_editor_read_the_audio_once_between_them(
    controller: AppController,
) -> None:
    run_id = recorded_run(controller)
    reader = CountingReader()
    playback = playback_with(controller, reader)

    drawn = playback.waveform(run_id, width=4)
    shape = playback.envelope(run_id)

    assert drawn == [0.0, 0.25, 0.5, 0.125]
    assert shape.tolist() == SHAPE.tolist()
    assert reader.read == [run_id]


def test_a_recording_opened_again_or_after_a_restart_reads_no_audio(
    controller: AppController,
) -> None:
    first, second = recorded_run(controller), recorded_run(controller)
    reader = CountingReader()
    playback = playback_with(controller, reader)
    for run_id in (first, second):
        playback.envelope(run_id)

    again = playback.envelope(first)
    restarted = playback_with(controller, reader).envelope(second)

    assert reader.read == [first, second]
    assert again == pytest.approx(SHAPE, abs=0.001)
    assert restarted == pytest.approx(SHAPE, abs=0.001)


def test_audio_that_changed_is_read_again(controller: AppController) -> None:
    run_id = recorded_run(controller)
    reader = CountingReader()
    playback = playback_with(controller, reader)
    playback.envelope(run_id)
    [track] = controller._s.store.audio.paths(run_id)
    track.write_bytes(track.read_bytes() + b"more")

    playback.envelope(run_id)
    assert reader.read == [run_id, run_id]
    playback_with(controller, reader).envelope(run_id)

    assert reader.read == [run_id, run_id]


def test_recordings_whose_files_look_alike_have_waves_of_their_own(
    controller: AppController,
) -> None:
    first, second = recorded_run(controller), recorded_run(controller)
    for run_id in (first, second):
        [track] = controller._s.store.audio.paths(run_id)
        make_old(track)
    reader = CountingReader()
    playback = playback_with(controller, reader)

    playback.envelope(first)
    playback.envelope(second)

    assert reader.read == [first, second]


def test_a_wave_that_cannot_be_stored_is_read_once_while_it_is_shown(
    controller: AppController,
) -> None:
    run_id = recorded_run(controller)
    wave_file(controller, run_id).mkdir()
    reader = CountingReader()
    playback = playback_with(controller, reader)

    first = playback.envelope(run_id)

    assert playback.envelope(run_id) is first
    assert reader.read == [run_id]


def test_the_wave_goes_with_the_audio(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    playback_with(controller, CountingReader()).envelope(run_id)
    assert wave_file(controller, run_id).exists()

    controller.actions.delete_audio(run_id)

    assert not wave_file(controller, run_id).exists()


def test_reading_a_wave_stops_between_two_blocks_once_halted(
    controller: AppController, clock: FakeClock
) -> None:
    run_id = sounding_run(controller, clock)
    paths = controller._s.store.audio.paths(run_id)

    with pytest.raises(HaltedError):
        playback_envelope(paths, halted=lambda: True)
    assert len(playback_envelope(paths, halted=lambda: False)) == pytest.approx(100, abs=3)


@given(
    st.lists(st.floats(0.0, 1.0, width=32), min_size=1, max_size=200),
    st.sampled_from([1.0, 0.01, 1e-6]),
)
@example([0.0, 0.0], 1.0)
@example([1.175494351e-38], 1.0)
@example([_QUIETEST, 700 * _QUIETEST, 1000 * _QUIETEST], 1.0)
def test_a_kept_wave_looks_like_the_one_read_however_quiet(
    peaks: list[float], volume: float
) -> None:
    shape = np.array(peaks, dtype=np.float32) * np.float32(volume)

    loudest, levels = packed(shape)
    back = unpacked(loudest, levels)

    assert len(levels) == len(shape)
    assert back == pytest.approx(shape, abs=loudest * 0.0021 + _QUIETEST)
    assert float(back.max()) == pytest.approx(loudest)


def test_audio_with_samples_that_are_no_number_has_a_wave(
    controller: AppController, tmp_path: Path
) -> None:
    samples = np.full(16_000, 0.5, dtype=np.float32)
    samples[[10, 5_000, 9_000]] = [np.nan, np.inf, -np.inf]
    source = tmp_path / "glitch.wav"
    sf.write(source, samples, 16_000, subtype="FLOAT")
    run_id = controller.actions.import_file(source).info.id

    drawn = controller.playback.waveform(run_id, width=10)

    assert drawn == pytest.approx([0.5, *[1.0 if n in {3, 5} else 0.5 for n in range(1, 10)]])


def test_a_wave_that_cannot_be_deleted_keeps_no_audio(
    controller: AppController, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    run_id = transcribed_run(controller)
    playback_with(controller, CountingReader()).envelope(run_id)
    real = Path.unlink

    def refuse_the_wave(self: Path, *, missing_ok: bool = False) -> None:
        if self.name == "waveform.json":
            msg = "read-only"
            raise PermissionError(msg)
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse_the_wave)

    controller.actions.delete_audio(run_id)

    assert controller._s.store.load_info(run_id).audio_deleted
    assert f"The wave of {run_id} could not be deleted" in caplog.text
