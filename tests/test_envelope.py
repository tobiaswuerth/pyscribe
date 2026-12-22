from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pyscribe.audio.peaks import ENVELOPE_PER_SECOND, columns, view_columns
from pyscribe.audio.playback import playback_envelope
from pyscribe.engine.audio_io import (
    AudioDecodeError,
)


def _whole(paths: list[Path], *, width: int) -> list[float]:
    shape = playback_envelope(paths, halted=lambda: False)
    return columns(shape, width=width, span=len(shape))


def test_the_waveform_follows_the_loudness_of_the_mixed_tracks(tmp_path: Path) -> None:
    rate = 48_000
    t = np.arange(rate) / rate
    loud_then_quiet = np.where(t < 0.5, 0.6, 0.0) * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "mic.flac", loud_then_quiet.astype(np.float32), rate, format="FLAC")

    shape = _whole([tmp_path / "mic.flac"], width=10)

    assert len(shape) == 10
    assert all(peak == pytest.approx(0.6, abs=0.05) for peak in shape[:4])
    assert all(peak < 0.05 for peak in shape[6:])


def test_a_waveform_measures_how_far_the_audio_swings_either_way(tmp_path: Path) -> None:
    pushed_down = np.full(16_000, -0.5, dtype=np.float32)
    sf.write(tmp_path / "mic.flac", pushed_down, 16_000, format="FLAC")

    shape = _whole([tmp_path / "mic.flac"], width=4)

    assert shape == pytest.approx([0.5] * 4, abs=0.01)


def test_the_envelope_holds_a_hundred_peaks_a_second_of_the_mixed_tracks(tmp_path: Path) -> None:
    rate = 48_000
    t = np.arange(rate) / rate
    loud_then_quiet = np.where(t < 0.5, 0.6, 0.0) * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "mic.flac", loud_then_quiet.astype(np.float32), rate, format="FLAC")

    shape = playback_envelope([tmp_path / "mic.flac"], halted=lambda: False)

    assert len(shape) == ENVELOPE_PER_SECOND
    assert all(peak == pytest.approx(0.6, abs=0.05) for peak in shape[2:48])
    assert all(peak < 0.05 for peak in shape[52:])


def test_a_part_of_the_envelope_is_drawn_in_as_many_columns_as_asked() -> None:
    shape = (np.arange(1000) / 1000).astype(np.float32)

    assert view_columns(shape, 2.0, 4.0, width=4) == pytest.approx([0.249, 0.299, 0.349, 0.399])
    assert len(view_columns(shape, 0.0, 0.5, width=10)) == 10
    assert view_columns(shape, 20.0, 30.0, width=10) == []


def test_a_part_shorter_than_its_columns_is_stretched_to_fill_them() -> None:
    shape = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    assert view_columns(shape, 0.0, 0.02, width=4) == pytest.approx([0.1, 0.1, 0.2, 0.2])


def test_audio_shorter_than_the_part_shown_fills_only_its_share() -> None:
    shape = np.full(100, 0.5, dtype=np.float32)

    assert view_columns(shape, 0.0, 4.0, width=8) == pytest.approx([0.5, 0.5])
    assert view_columns(shape, 0.5, 1.5, width=4) == pytest.approx([0.5, 0.5])


def test_the_envelope_of_tracks_without_audio_says_so(tmp_path: Path) -> None:
    sf.write(tmp_path / "mic.flac", np.zeros(0, dtype=np.float32), 16_000, format="FLAC")

    with pytest.raises(AudioDecodeError, match="no audio to play"):
        playback_envelope([tmp_path / "mic.flac"], halted=lambda: False)
