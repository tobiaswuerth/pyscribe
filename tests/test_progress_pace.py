"""The time a stage has left, at the pace it has had so far."""

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pyscribe.domain.progress import ESTIMATE_AFTER_DONE, ESTIMATE_AFTER_S, Pace, pace_after


def test_a_stage_half_done_in_a_minute_has_a_minute_left() -> None:
    pace = pace_after(None, "Transcribing", 100.0, 0.0)

    assert pace.remaining_s(160.0, 0.5) == pytest.approx(60.0)


def test_the_pace_counts_from_the_first_report_of_the_stage() -> None:
    pace = pace_after(None, "Finding speakers", 10.0, 0.2)

    assert pace.remaining_s(40.0, 0.5) == pytest.approx(50.0)


def test_there_is_no_estimate_before_the_stage_has_run_a_while() -> None:
    pace = pace_after(None, "Transcribing", 0.0, 0.0)

    assert pace.remaining_s(ESTIMATE_AFTER_S - 0.1, 0.5) is None
    assert pace.remaining_s(ESTIMATE_AFTER_S + 60, ESTIMATE_AFTER_DONE / 2) is None
    assert pace.remaining_s(ESTIMATE_AFTER_S, ESTIMATE_AFTER_DONE) is not None


def test_a_stage_half_done_in_two_seconds_has_no_estimate_yet() -> None:
    pace = pace_after(None, "Reading audio", 0.0, 0.0)

    assert pace.remaining_s(2.0, 0.5) is None


def test_a_new_stage_starts_its_own_pace() -> None:
    first = pace_after(None, "Transcribing", 0.0, 0.0)

    second = pace_after(first, "Finding speakers", 300.0, 0.0)

    assert second == Pace("Finding speakers", 300.0, 0.0)


def test_the_same_stage_keeps_its_pace() -> None:
    first = pace_after(None, "Transcribing", 0.0, 0.1)

    assert pace_after(first, "Transcribing", 30.0, 0.4) is first


def test_a_stage_that_starts_over_starts_its_pace_over() -> None:
    first = pace_after(None, "Downloading speech model", 0.0, 0.6)

    assert pace_after(first, "Downloading speech model", 20.0, 0.1) == Pace(
        "Downloading speech model", 20.0, 0.1
    )


def test_a_finished_stage_has_nothing_left() -> None:
    pace = pace_after(None, "Transcribing", 0.0, 0.0)

    assert pace.remaining_s(90.0, 1.0) == 0.0


@given(
    began=st.floats(0, 1e6),
    elapsed=st.floats(ESTIMATE_AFTER_S, 1e5),
    start=st.floats(0, 0.9),
    done=st.floats(ESTIMATE_AFTER_DONE, 1.0),
)
@example(began=3.2, elapsed=5.0, start=0.0, done=1.0)
def test_the_time_left_is_never_negative_and_shrinks_as_the_stage_goes_on(
    began: float, elapsed: float, start: float, done: float
) -> None:
    fraction = min(start + done, 1.0)
    now = began + elapsed
    pace = Pace("Transcribing", began, start)

    left = pace.remaining_s(now, fraction)

    if fraction - start < ESTIMATE_AFTER_DONE or now - began < ESTIMATE_AFTER_S:
        assert left is None
    else:
        assert left is not None
        assert left >= 0.0
        later = pace.remaining_s(now, min(fraction + 0.01, 1.0))
        assert later is not None
        assert later <= left
