"""A track's loudness as its lane shows it: the peak of every tenth of a second, in columns."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.audio.backend import Block
from pyscribe.audio.peaks import Peaks, columns

RATE = 1000
"""Samples per second: a peak is taken every 100 of them."""


def _values(peaks: Peaks) -> list[float]:
    """Return every peak: as many columns as peaks, one each."""
    return peaks.columns(width=peaks.count, span=peaks.count)


def _ramp(peaks: list[float]) -> Block:
    """Return 100 samples per value, each block peaking at its value (negative half the time)."""
    blocks = [np.full(100, -p if n % 2 else p, dtype=np.float32) for n, p in enumerate(peaks)]
    return np.concatenate(blocks)


def test_the_peak_of_every_tenth_of_a_second_is_kept() -> None:
    peaks = Peaks(RATE)

    peaks.add(_ramp([0.125, 0.5, 0.25]))

    assert _values(peaks) == [0.125, 0.5, 0.25]


def test_blocks_that_split_a_tenth_add_up_to_its_peak() -> None:
    peaks = Peaks(RATE)
    samples = _ramp([0.25, 0.875, 0.375, 0.5])

    for block in np.split(samples, [7, 150, 151, 299, 300]):
        peaks.add(block)

    assert _values(peaks) == [0.25, 0.875, 0.375, 0.5]


def test_the_tenth_being_recorded_shows_its_peak_so_far() -> None:
    peaks = Peaks(RATE)

    peaks.add(np.full(150, 0.25, dtype=np.float32))
    assert _values(peaks) == [0.25, 0.25]

    peaks.add(np.full(50, 0.5, dtype=np.float32))
    peaks.add(np.full(10, 0.125, dtype=np.float32))
    assert _values(peaks) == [0.25, 0.5, 0.125]


def test_an_empty_block_changes_nothing() -> None:
    peaks = Peaks(RATE)

    peaks.add(np.zeros(0, dtype=np.float32))

    assert _values(peaks) == []


def test_a_short_recording_fills_the_lane_from_the_left() -> None:
    assert columns([0.1, 0.2, 0.3], width=6, span=6) == [0.1, 0.2, 0.3]


def test_a_long_recording_is_folded_to_the_loudest_of_each_column() -> None:
    values = [0.1, 0.9, 0.2, 0.3, 0.8, 0.1, 0.0, 0.05]

    assert columns(values, width=4, span=4) == [0.9, 0.3, 0.8, 0.05]


def test_the_span_keeps_a_short_recording_at_its_scale() -> None:
    assert columns([0.5] * 4, width=4, span=8) == [0.5, 0.5]


def test_nothing_recorded_is_an_empty_lane() -> None:
    assert columns([], width=10, span=100) == []


@given(
    st.lists(st.floats(0, 1, width=32), max_size=300),
    st.integers(1, 80),
    st.integers(1, 400),
)
def test_columns_keep_the_loudest_peak_and_never_exceed_the_width(
    values: list[float], width: int, span: int
) -> None:
    folded = columns(values, width=width, span=span)

    assert len(folded) <= width
    assert max(folded, default=0.0) == max(values, default=0.0)
    assert len(folded) == min(width, -(-len(values) * width // max(span, len(values))))


@given(st.lists(st.floats(-1, 1, width=32), min_size=1, max_size=2000), st.integers(1, 50))
def test_any_split_into_blocks_gives_the_same_peaks(samples: list[float], cuts: int) -> None:
    whole, pieces = Peaks(RATE), Peaks(RATE)
    signal = np.array(samples, dtype=np.float32)

    whole.add(signal)
    for block in np.array_split(signal, cuts):
        pieces.add(block)

    assert _values(pieces) == _values(whole)
    expected = [float(np.abs(signal[i : i + 100]).max()) for i in range(0, len(signal), 100)]
    assert _values(whole) == expected


@pytest.mark.parametrize("rate", [11025, 44101, 48000, 7])
def test_a_rate_of_no_whole_tenth_still_keeps_ten_peaks_a_second(rate: int) -> None:
    peaks = Peaks(rate)
    silence = np.zeros(rate * 60, dtype=np.float32)

    for block in np.array_split(silence, 977):
        peaks.add(block)

    assert peaks.count == 600


def test_nan_reads_as_silence_and_an_overload_as_full_scale() -> None:
    peaks = Peaks(RATE)
    nan = np.full(100, np.nan, dtype=np.float32)
    over = np.array([np.inf, *([0.0] * 99)], dtype=np.float32)
    under = np.array([-5.0, *([np.nan] * 99)], dtype=np.float32)

    for block in (nan, over, under):
        peaks.add(block)

    assert _values(peaks) == [0.0, 1.0, 1.0]
