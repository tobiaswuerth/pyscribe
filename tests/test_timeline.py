from itertools import accumulate, pairwise

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.timeline import Timeline, expected_frames, silence_frames_needed


def test_active_seconds_excludes_pauses() -> None:
    timeline = Timeline(started_at=100.0)
    timeline.pause(at=110.0)
    timeline.resume(at=130.0)

    assert timeline.active_seconds(at=105.0) == 5.0
    assert timeline.active_seconds(at=120.0) == 10.0
    assert timeline.active_seconds(at=140.0) == 20.0


def test_open_pause_freezes_active_time() -> None:
    timeline = Timeline(started_at=0.0)
    timeline.pause(at=3.0)

    assert timeline.paused
    assert timeline.active_seconds(at=50.0) == 3.0
    assert timeline.is_paused_at(at=4.0)
    assert not timeline.is_paused_at(at=2.0)


def test_before_start_is_zero() -> None:
    assert Timeline(started_at=10.0).active_seconds(at=5.0) == 0.0


def test_pause_twice_is_rejected() -> None:
    timeline = Timeline(started_at=0.0)
    timeline.pause(at=1.0)
    with pytest.raises(InvalidTransitionError, match="already paused"):
        timeline.pause(at=2.0)


def test_resume_without_pause_is_rejected() -> None:
    with pytest.raises(InvalidTransitionError, match="not paused"):
        Timeline(started_at=0.0).resume(at=1.0)


def test_events_must_not_go_back_in_time() -> None:
    timeline = Timeline(started_at=10.0)
    with pytest.raises(ValueError, match="before"):
        timeline.pause(at=9.0)


toggle_gaps = st.lists(st.floats(min_value=0.0, max_value=100.0), max_size=8)
probes = st.lists(st.floats(min_value=-10.0, max_value=1000.0), min_size=1, max_size=20)


def _timeline_with_toggles(gaps: list[float]) -> Timeline:
    timeline = Timeline(started_at=0.0)
    now = 0.0
    for gap in gaps:
        now += gap
        if timeline.paused:
            timeline.resume(at=now)
        else:
            timeline.pause(at=now)
    return timeline


@given(toggle_gaps, probes)
def test_active_seconds_is_monotonic_and_bounded(gaps: list[float], times: list[float]) -> None:
    timeline = _timeline_with_toggles(gaps)
    readings = [timeline.active_seconds(at=t) for t in sorted(times)]

    assert all(a <= b + 1e-9 for a, b in pairwise(readings))
    assert all(0.0 <= r <= max(t, 0.0) + 1e-9 for r, t in zip(readings, sorted(times), strict=True))


@given(toggle_gaps, st.floats(min_value=0.0, max_value=1000.0))
@example(gaps=[2**-23, 2**-23, 2**-23], probe=2**-23)  # paused at both ends, active in between
def test_active_time_does_not_advance_while_paused(gaps: list[float], probe: float) -> None:
    timeline = _timeline_with_toggles(gaps)
    later = probe + 1e-3
    still_the_same_pause = not any(probe < toggle <= later for toggle in accumulate(gaps))
    if timeline.is_paused_at(at=probe) and still_the_same_pause:
        assert timeline.active_seconds(at=later) == pytest.approx(
            timeline.active_seconds(at=probe), abs=1e-9
        )


def test_expected_frames_rounds_to_nearest_frame() -> None:
    assert expected_frames(active_seconds=1.0, sample_rate=48_000) == 48_000
    assert expected_frames(active_seconds=0.00001, sample_rate=48_000) == 0


@pytest.mark.parametrize(
    ("expected", "written", "tolerance", "needed"),
    [
        (48_000, 48_000, 4_800, 0),  # in sync
        (48_000, 44_000, 4_800, 0),  # small jitter is left alone
        (48_000, 40_000, 4_800, 8_000),  # a real gap is filled up to the clock
        (48_000, 50_000, 4_800, 0),  # never negative
    ],
)
def test_silence_frames_needed(expected: int, written: int, tolerance: int, needed: int) -> None:
    assert silence_frames_needed(expected=expected, written=written, tolerance=tolerance) == needed


@given(st.integers(0, 10**9), st.integers(0, 10**9), st.integers(0, 10**6))
def test_padding_never_overshoots_the_clock(expected: int, written: int, tolerance: int) -> None:
    pad = silence_frames_needed(expected=expected, written=written, tolerance=tolerance)

    assert pad >= 0
    assert pad == 0 or written + pad == expected
    assert expected - (written + pad) <= tolerance or pad > 0
