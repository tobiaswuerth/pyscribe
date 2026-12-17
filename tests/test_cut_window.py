from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.cut_edit import (
    Window,
    ruler_ticks,
)

DURATION = 30.0
SLOP = 0.1


_TIME = st.floats(min_value=-10.0, max_value=DURATION + 10.0, allow_nan=False)


def test_zooming_keeps_the_time_under_the_pointer_where_it_is() -> None:
    window = Window(DURATION)

    window.zoom(0.5, around_s=15.0)
    assert (window.start_s, window.end_s) == (7.5, 22.5)
    window.zoom(0.5, around_s=7.5)
    assert (window.start_s, window.end_s) == (7.5, 15.0)


def test_a_window_stays_within_the_recording_and_no_narrower_than_two_seconds() -> None:
    window = Window(DURATION)

    window.zoom(0.001, around_s=29.9)
    assert (window.start_s, window.end_s) == pytest.approx((29.9 * 28 / 30, 29.9 * 28 / 30 + 2))
    window.scroll(100.0)
    assert (window.start_s, window.end_s) == (28.0, DURATION)
    window.scroll(-100.0)
    assert (window.start_s, window.end_s) == (0.0, 2.0)
    window.zoom(10.0, around_s=1.0)
    assert (window.start_s, window.end_s) == (0.0, 20.0)
    window.zoom(10.0, around_s=1.0)
    assert (window.start_s, window.end_s) == (0.0, DURATION)


def test_a_window_shows_a_span_asked_for_and_fits_the_whole_recording() -> None:
    window = Window(DURATION)

    window.show(10.0, 10.5)
    assert (window.start_s, window.end_s) == (9.25, 11.25)
    window.show(25.0, 40.0)
    assert (window.start_s, window.end_s) == (15.0, DURATION)
    window.fit()
    assert (window.start_s, window.end_s) == (0.0, DURATION)


def test_a_window_follows_playback_a_page_at_a_time() -> None:
    window = Window(DURATION)
    window.show(0.0, 10.0)

    window.follow(5.0)
    assert window.start_s == 0.0
    window.follow(10.5)
    assert (window.start_s, window.end_s) == pytest.approx((10.0, 20.0))
    window.follow(2.0)
    assert (window.start_s, window.end_s) == pytest.approx((2.0, 12.0))


def test_a_window_turns_a_place_on_the_wave_into_a_time_and_back() -> None:
    window = Window(DURATION)
    window.show(10.0, 20.0)

    assert window.at(0.25) == 12.5
    assert window.fraction(17.5) == 0.75


def test_a_recording_shorter_than_two_seconds_is_shown_whole() -> None:
    window = Window(1.5)

    window.zoom(0.1, around_s=0.5)

    assert (window.start_s, window.end_s) == (0.0, 1.5)


_WINDOW_STEP = st.one_of(
    st.builds(
        lambda factor, around: lambda w: w.zoom(factor, around_s=around),
        st.floats(0.01, 100.0),
        _TIME,
    ),
    st.builds(lambda by: lambda w: w.scroll(by), st.floats(-100.0, 100.0)),
    st.builds(lambda a, b: lambda w: w.show(a, b), _TIME, _TIME),
    st.builds(lambda at: lambda w: w.follow(at), _TIME),
)


@given(st.lists(_WINDOW_STEP, max_size=20))
def test_a_window_always_shows_a_part_of_the_recording(
    steps: list[Callable[[Window], None]],
) -> None:
    window = Window(DURATION)
    for step in steps:
        step(window)

        assert 0.0 <= window.start_s < window.end_s <= DURATION
        assert window.end_s - window.start_s >= 2.0 - 1e-9


def test_an_edge_of_the_window_dragged_keeps_the_other_where_it_is() -> None:
    window = Window(DURATION)
    window.show(10.0, 20.0)

    window.stretch(0, 4.0)
    assert (window.start_s, window.end_s) == (4.0, 20.0)
    window.stretch(1, 5.0)
    assert (window.start_s, window.end_s) == (4.0, 6.0)
    window.stretch(0, 100.0)
    assert (window.start_s, window.end_s) == (4.0, 6.0)
    window.stretch(1, 100.0)
    assert (window.start_s, window.end_s) == (4.0, DURATION)


@given(_TIME, st.floats(0.0, 100_000.0))
def test_the_ruler_marks_times_within_the_window_in_order(start: float, span: float) -> None:
    ticks = ruler_ticks(start, start + span)

    assert 1 <= len(ticks) <= 8 or span < 0.5
    assert all(start <= tick <= start + span for tick in ticks)
    assert ticks == sorted(set(ticks))
