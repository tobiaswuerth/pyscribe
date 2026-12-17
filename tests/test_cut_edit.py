import itertools
from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.cut_edit import (
    CutDraft,
    Selection,
    Window,
    format_tenths,
    ruler_ticks,
    segments,
)
from pyscribe.domain.cuts import Cut

DURATION = 30.0
SLOP = 0.1


def _dragged(start: float, end: float) -> Selection:
    selection = Selection(DURATION)
    selection.press(start, shift=False, slop_s=SLOP)
    selection.move(end)
    selection.release()
    return selection


def test_a_drag_across_the_wave_selects_that_part() -> None:
    assert _dragged(20.0, 10.0).selected == (10.0, 20.0)
    assert _dragged(20.0, 10.0).cursor is None


def test_a_click_places_the_cursor_and_selects_nothing() -> None:
    selection = _dragged(10.0, 10.05)

    assert (selection.cursor, selection.selected) == (10.0, None)


def test_a_shift_click_selects_from_the_cursor_and_a_drag_goes_on_from_there() -> None:
    selection = _dragged(10.0, 10.0)

    selection.press(25.0, shift=True, slop_s=SLOP)
    assert selection.selected == (10.0, 25.0)
    selection.move(28.0)
    selection.release()

    assert selection.selected == (10.0, 28.0)


def test_a_shift_click_moves_the_nearer_edge_of_a_selection() -> None:
    selection = _dragged(10.0, 20.0)

    selection.press(5.0, shift=True, slop_s=SLOP)
    selection.release()

    assert selection.selected == (5.0, 20.0)


def test_a_shift_click_without_a_cursor_starts_a_new_selection() -> None:
    selection = Selection(DURATION)

    selection.press(12.0, shift=True, slop_s=SLOP)
    selection.move(14.0)
    selection.release()

    assert selection.selected == (12.0, 14.0)


def test_an_edge_dragged_past_the_other_turns_into_it() -> None:
    selection = _dragged(10.0, 20.0)

    selection.grab(1)
    selection.move(5.0)
    selection.move(7.0)
    selection.release()

    assert selection.selected == (7.0, 10.0)


def test_an_edge_moved_by_keys_stops_at_the_other_edge_and_at_the_ends() -> None:
    selection = _dragged(10.0, 20.0)

    selection.nudge(0, -0.1)
    assert selection.selected == pytest.approx((9.9, 20.0))
    selection.nudge(0, 30.0)
    assert selection.selected == (20.0, 20.0)
    selection.nudge(1, 100.0)
    assert selection.selected == (20.0, DURATION)


def test_nudging_or_grabbing_without_a_selection_changes_nothing() -> None:
    selection = Selection(DURATION)

    selection.nudge(0, 1.0)
    selection.grab(1)
    selection.move(5.0)
    selection.release()

    assert (selection.selected, selection.cursor) == (None, None)


def test_a_drag_beyond_the_wave_stops_at_the_ends_of_the_recording() -> None:
    assert _dragged(-5.0, 1e9).selected == (0.0, DURATION)


def test_clearing_unselects_and_removes_the_cursor() -> None:
    selection = _dragged(10.0, 20.0)
    selection.clear()

    assert (selection.selected, selection.cursor) == (None, None)


_TIME = st.floats(min_value=-10.0, max_value=DURATION + 10.0, allow_nan=False)
_STEP = st.one_of(
    st.tuples(st.just("press"), _TIME, st.booleans()),
    st.tuples(st.just("move"), _TIME),
    st.tuples(st.just("release")),
    st.tuples(st.just("grab"), st.integers(0, 1)),
    st.tuples(st.just("nudge"), st.integers(0, 1), st.floats(-40.0, 40.0)),
    st.tuples(st.just("clear")),
)


@given(st.lists(_STEP, max_size=30))
def test_a_selection_stays_in_order_and_within_the_recording(
    steps: list[tuple[object, ...]],
) -> None:
    selection = Selection(DURATION)
    for step in steps:
        match step:
            case ("press", float() as at, bool() as shift):
                selection.press(at, shift=shift, slop_s=SLOP)
            case ("move", float() as at):
                selection.move(at)
            case ("grab", int() as edge):
                selection.grab(edge)
            case ("nudge", int() as edge, float() as by):
                selection.nudge(edge, by)
            case ("release",):
                selection.release()
            case _:
                selection.clear()

        if selection.selected is not None:
            start, end = selection.selected
            assert 0.0 <= start <= end <= DURATION
        if selection.cursor is not None:
            assert 0.0 <= selection.cursor <= DURATION


def test_including_a_part_of_an_excluded_one_splits_it_and_including_all_undoes_it() -> None:
    draft = CutDraft((Cut(start_s=10.0, end_s=20.0),), DURATION)

    draft.include((12.0, 15.0))
    split = draft.cuts, draft.changed
    draft.exclude((11.0, 16.0))

    assert split == ((Cut(start_s=10.0, end_s=12.0), Cut(start_s=15.0, end_s=20.0)), True)
    assert (draft.cuts, draft.changed) == ((Cut(start_s=10.0, end_s=20.0),), False)


def test_marking_the_selection_changes_its_part_and_no_selection_changes_nothing() -> None:
    draft = CutDraft((), DURATION)

    draft.mark(Selection(DURATION), exclude=True)
    unselected = draft.cuts
    draft.mark(_dragged(10.0, 20.0), exclude=True)
    excluded = draft.cuts
    draft.mark(_dragged(12.0, 18.0), exclude=False)

    assert (unselected, excluded) == ((), (Cut(start_s=10.0, end_s=20.0),))
    assert draft.cuts == (Cut(start_s=10.0, end_s=12.0), Cut(start_s=18.0, end_s=20.0))


def test_excluding_all_of_the_recording_is_refused_and_changes_nothing() -> None:
    draft = CutDraft((), DURATION)

    with pytest.raises(ValueError, match="Leave some of the recording"):
        draft.exclude((0.0, DURATION))

    assert (draft.cuts, draft.changed) == ((), False)


_SPAN = st.tuples(_TIME, _TIME).map(lambda span: (min(span), max(span)))


@given(st.lists(st.tuples(st.booleans(), _SPAN), max_size=10))
def test_the_last_part_included_or_excluded_is_what_it_was_marked(
    marks: list[tuple[bool, tuple[float, float]]],
) -> None:
    draft = CutDraft((), DURATION)
    for exclude, span in marks:
        try:
            (draft.exclude if exclude else draft.include)(span)
        except ValueError:
            continue
        start, end = max(0.0, span[0]), min(DURATION, span[1])
        middle = (start + end) / 2
        if end > start:
            states = segments(draft.cuts, None, middle, middle + 1e-9)
            assert states[0][2] == ("excluded" if exclude else "included")


def test_the_parts_shown_are_included_selected_or_excluded_in_order() -> None:
    cuts = (Cut(start_s=5.0, end_s=10.0), Cut(start_s=20.0, end_s=25.0))

    shown = segments(cuts, (8.0, 22.0), 0.0, DURATION)

    assert shown == [
        (0.0, 5.0, "included"),
        (5.0, 8.0, "excluded"),
        (8.0, 22.0, "selected"),
        (22.0, 25.0, "excluded"),
        (25.0, DURATION, "included"),
    ]
    assert segments(cuts, None, 6.0, 7.0) == [(6.0, 7.0, "excluded")]


@given(st.lists(_SPAN, max_size=6), st.one_of(st.none(), _SPAN), _SPAN)
def test_the_parts_shown_cover_the_window_without_gaps(
    excluded: list[tuple[float, float]],
    selected: tuple[float, float] | None,
    shown: tuple[float, float],
) -> None:
    draft = CutDraft((), DURATION)
    for span in excluded:
        try:
            draft.exclude(span)
        except ValueError:
            continue
    start, end = max(0.0, shown[0]), min(DURATION, shown[1])
    if end <= start:
        return

    parts = segments(draft.cuts, selected, start, end)

    assert parts[0][0] == start
    assert parts[-1][1] == end
    assert all(a[1] == b[0] and a[2] != b[2] for a, b in itertools.pairwise(parts))
    assert all(part[0] < part[1] for part in parts)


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


@pytest.mark.parametrize(
    ("start", "end", "ticks"),
    [
        (0.0, 30.0, [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]),
        (10.2, 12.0, [10.5, 11.0, 11.5, 12.0]),
        (0.0, 3725.0, [0.0, 600.0, 1200.0, 1800.0, 2400.0, 3000.0, 3600.0]),
        (100.0, 100.0, [100.0]),
    ],
)
def test_the_ruler_marks_round_times_no_more_than_eight(
    start: float, end: float, ticks: list[float]
) -> None:
    assert ruler_ticks(start, end) == ticks


@given(_TIME, st.floats(0.0, 100_000.0))
def test_the_ruler_marks_times_within_the_window_in_order(start: float, span: float) -> None:
    ticks = ruler_ticks(start, start + span)

    assert 1 <= len(ticks) <= 8 or span < 0.5
    assert all(start <= tick <= start + span for tick in ticks)
    assert ticks == sorted(set(ticks))


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [(0.0, "0:00.0"), (7.36, "0:07.3"), (62.99, "1:02.9"), (3725.5, "1:02:05.5"), (-1.0, "0:00.0")],
)
def test_a_time_in_the_editor_is_shown_to_the_tenth(seconds: float, shown: str) -> None:
    assert format_tenths(seconds) == shown
