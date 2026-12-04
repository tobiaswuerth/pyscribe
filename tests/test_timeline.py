from itertools import accumulate, pairwise

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.timeline import Arrival, Step, Timeline, align, expected_frames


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


TOLERANCE = 40  # frames; a rate of 1000 Hz makes one frame a millisecond
SETTLE_S = 0.25


def _arrivals(blocks: list[tuple[int, int]], age_s: float = 0.0) -> list[Arrival]:
    """Blocks given as (end of the block on the clock, length), all as old as `age_s`."""
    return [Arrival(end=end, length=length, age_s=age_s) for end, length in blocks]


def _align(
    arrivals: list[Arrival], *, written: int = 0, final: bool = False, tolerance: int = TOLERANCE
) -> list[Step]:
    return align(arrivals, written=written, tolerance=tolerance, settle_s=SETTLE_S, final=final)


def test_blocks_on_the_clock_are_written_as_they_are() -> None:
    steps = _align(_arrivals([(20, 20), (40, 20), (65, 20)]))  # the last one 5 ms late

    assert steps == [Step(0, 0)] * 3


def test_a_gap_is_filled_with_silence_once_it_has_settled() -> None:
    gap = _arrivals([(1500, 20), (1520, 20)], age_s=SETTLE_S)  # 1 s of nothing before 1480

    assert _align(gap, written=500) == [Step(980, 0), Step(0, 0)]


def test_a_gap_that_may_still_be_a_catch_up_waits() -> None:
    fresh = _arrivals([(1500, 20), (1500, 20)], age_s=0.0)  # a burst has just begun

    assert _align(fresh, written=500) == []
    assert _align(fresh, written=500, final=True) == [Step(960, 0), Step(0, 0)]


def test_a_burst_after_a_stall_is_audio_not_extra_time() -> None:
    burst = _arrivals([(1600, 20)] * 30)  # 0.6 s of audio, all stamped at the end of the stall

    assert _align(burst, written=1000) == [Step(0, 0)] * 30


def test_the_rest_of_a_burst_decides_about_its_start() -> None:
    first_ten = _arrivals([(1600, 20)] * 10)
    whole_burst = _arrivals([(1600, 20)] * 30)

    assert _align(first_ten, written=1000) == []
    assert _align(whole_burst, written=1000)[0] == Step(0, 0)


def test_a_track_ahead_of_the_clock_drops_the_surplus() -> None:
    ahead = _arrivals([(1000, 100), (1100, 100)])  # the first block would end 60 frames late

    assert _align(ahead, written=960) == [Step(0, 60), Step(0, 0)]


def test_a_difference_of_exactly_the_tolerance_is_left_alone() -> None:
    block = [(1000, 100)]

    assert _align(_arrivals(block), written=1000 - 100 - TOLERANCE) == [Step(0, 0)]  # behind
    assert _align(_arrivals(block), written=1000 - 100 + TOLERANCE) == [Step(0, 0)]  # ahead
    assert _align(_arrivals(block), written=1000 - 100 - TOLERANCE - 1, final=True) == [
        Step(TOLERANCE + 1, 0)
    ]
    assert _align(_arrivals(block), written=1000 - 100 + TOLERANCE + 1) == [Step(0, TOLERANCE + 1)]


def test_a_surplus_is_dropped_across_blocks_that_are_too_short() -> None:
    ahead = _arrivals([(1000, 20), (1020, 20), (1040, 20), (1060, 20)])

    steps = _align(ahead, written=1070)  # 90 frames ahead of where the first block ends

    assert steps == [Step(0, 20)] * 3 + [Step(0, 0)]  # the rest is within the tolerance


@st.composite
def _stalled_stream(draw: st.DrawFn) -> list[tuple[int, int]]:
    """Contiguous audio from frame 0 whose blocks reach the queue late, the last one on time."""
    lengths = draw(st.lists(st.integers(1, 60), min_size=1, max_size=40))
    delays = draw(st.lists(st.integers(0, 2_000), min_size=len(lengths), max_size=len(lengths)))
    delays[-1] = draw(st.integers(0, TOLERANCE))
    return [
        (total + delay, length)
        for total, length, delay in zip(accumulate(lengths), lengths, delays, strict=True)
    ]


@given(blocks=_stalled_stream(), final=st.booleans())
def test_audio_that_caught_up_is_never_padded_or_cut(
    *, blocks: list[tuple[int, int]], final: bool
) -> None:
    assert _align(_arrivals(blocks), final=final) == [Step(0, 0)] * len(blocks)


@given(
    st.lists(st.integers(1, 60), min_size=1, max_size=30),
    st.integers(TOLERANCE + 1, 100_000),
    st.integers(0, 29),
)
def test_a_real_gap_is_filled_to_within_the_tolerance(
    lengths: list[int], gap: int, at: int
) -> None:
    at = min(at, len(lengths) - 1)
    ends, clock = [], 0
    for index, length in enumerate(lengths):
        clock += (gap if index == at else 0) + length
        ends.append((clock, length))

    steps = _align(_arrivals(ends), final=True)

    assert sum(step.silence for step in steps) == gap
    assert all(step.skip == 0 for step in steps)


@given(
    blocks=st.lists(st.tuples(st.integers(0, 10_000), st.integers(1, 60)), min_size=1, max_size=30),
    written=st.integers(0, 10_000),
    final=st.booleans(),
)
def test_steps_only_add_silence_or_drop_audio_and_end_near_the_clock(
    *, blocks: list[tuple[int, int]], written: int, final: bool
) -> None:
    arrivals = _arrivals(blocks)
    steps = _align(arrivals, written=written, final=final)

    assert all(
        s.silence >= 0 and 0 <= s.skip <= a.length for s, a in zip(steps, arrivals, strict=False)
    )
    assert all(s.silence == 0 or s.skip == 0 for s in steps)
    if final:
        assert len(steps) == len(arrivals)
        after = written + sum(
            s.silence + a.length - s.skip for s, a in zip(steps, arrivals, strict=True)
        )
        last_lag = arrivals[-1].end - after
        assert last_lag <= TOLERANCE


def test_blocks_behind_one_that_still_waits_wait_too() -> None:
    young = Arrival(end=1500, length=20, age_s=0.0)  # may still be a catch-up
    settled = Arrival(end=1520, length=20, age_s=SETTLE_S)  # but its own wait is over

    assert _align([young, settled]) == []


def test_a_block_that_later_blocks_show_to_be_on_the_clock_is_not_cut() -> None:
    # Judged alone the first block is 50 frames ahead; the second says it is 30: within tolerance
    # of the least that can be told, so nothing is dropped.
    steps = _align(_arrivals([(100, 20), (140, 20)]), written=130)

    assert steps == [Step(0, 0), Step(0, 0)]


def test_steps_and_arrivals_are_immutable_values() -> None:
    assert hash(Step(1, 2)) == hash(Step(1, 2))
    assert hash(Arrival(1, 2, 0.5)) == hash(Arrival(1, 2, 0.5))
