import itertools
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from samples import NOW

from pyscribe.domain.cuts import (
    Cut,
    cut_at,
    cut_length,
    saved_cuts,
    with_cut,
    within,
    without_span,
)
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, Utterance, kept_transcript

HOUR = 3600.0


def _transcript(*spans: tuple[float, float]) -> Transcript:
    utterances = tuple(
        Utterance(start=start, end=end, speaker="Speaker 1", text=f"from {start:g}")
        for start, end in spans
    )
    return Transcript(utterances=utterances, model="german-turbo", language="de")


def test_a_cut_is_kept_within_the_recording_and_joins_those_it_touches() -> None:
    cuts = with_cut((), 50.0, 70.0, duration_s=100.0)
    cuts = with_cut(cuts, -5.0, 10.0, duration_s=100.0)
    cuts = with_cut(cuts, 65.0, 80.0, duration_s=100.0)
    cuts = with_cut(cuts, 95.0, 120.0, duration_s=100.0)

    assert cuts == (
        Cut(start_s=0.0, end_s=10.0),
        Cut(start_s=50.0, end_s=80.0),
        Cut(start_s=95.0, end_s=100.0),
    )
    assert cut_length(within(cuts, 100.0)) == 45.0


@pytest.mark.parametrize(
    ("start_s", "end_s", "said"),
    [
        (30.0, 30.2, "at least half a second"),
        (120.0, 130.0, "at least half a second"),
        (0.0, 100.0, "Leave some of the recording"),
        (math.nan, 10.0, "times must be numbers"),
    ],
    ids=["too short", "after the end", "all of it", "no number"],
)
def test_a_cut_that_cannot_be_made_says_why(start_s: float, end_s: float, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        with_cut((), start_s, end_s, duration_s=100.0)


def test_a_time_falls_into_the_cut_around_it_or_none() -> None:
    cuts = with_cut(with_cut((), 10.0, 20.0, duration_s=100.0), 40.0, 50.0, duration_s=100.0)

    assert cut_at(cuts, 15.0) == Cut(start_s=10.0, end_s=20.0)
    assert cut_at(cuts, 45.0) == Cut(start_s=40.0, end_s=50.0)
    assert cut_at(cuts, 30.0) is None


def test_a_line_whose_middle_is_cut_is_left_out() -> None:
    transcript = _transcript((0.0, 4.0), (5.0, 9.0), (9.0, 13.0), (20.0, 30.0))
    cuts = (Cut(start_s=6.0, end_s=12.0),)

    kept = kept_transcript(transcript, cuts)

    assert [u.start for u in kept.utterances] == [0.0, 20.0]
    assert kept_transcript(transcript, ()) is transcript


_TIME = st.floats(min_value=-10.0, max_value=HOUR + 10.0, allow_nan=False)


@given(st.lists(st.tuples(_TIME, _TIME), max_size=12))
def test_cuts_stay_ordered_apart_and_within_the_recording(spans: list[tuple[float, float]]) -> None:
    cuts: tuple[Cut, ...] = ()
    for start_s, end_s in spans:
        try:
            cuts = with_cut(cuts, start_s, end_s, duration_s=HOUR)
        except ValueError:
            continue

    assert all(0.0 <= c.start_s < c.end_s <= HOUR for c in cuts)
    assert all(a.end_s < b.start_s for a, b in itertools.pairwise(cuts))
    assert cut_length(within(cuts, HOUR)) < HOUR


@given(
    st.lists(st.tuples(_TIME, _TIME), max_size=6),
    st.lists(st.tuples(_TIME, st.floats(min_value=0.0, max_value=60.0)), max_size=20),
)
def test_no_line_kept_has_its_middle_in_a_cut(
    spans: list[tuple[float, float]], lines: list[tuple[float, float]]
) -> None:
    cuts: tuple[Cut, ...] = ()
    for start_s, end_s in spans:
        try:
            cuts = with_cut(cuts, start_s, end_s, duration_s=HOUR)
        except ValueError:
            continue
    transcript = _transcript(*((start, start + length) for start, length in lines))

    kept = kept_transcript(transcript, cuts)

    assert all(cut_at(cuts, (u.start + u.end) / 2) is None for u in kept.utterances)
    assert len(kept.utterances) + sum(
        cut_at(cuts, (u.start + u.end) / 2) is not None for u in transcript.utterances
    ) == len(transcript.utterances)


@pytest.mark.parametrize(
    "span",
    [
        '{"start_s": 0, "end_s": Infinity}',
        '{"start_s": NaN, "end_s": 1}',
        '{"start_s": 2, "end_s": 2}',
        '{"start_s": -1, "end_s": 2}',
        '{"start_s": 3, "end_s": 2}',
    ],
    ids=["endless", "no number", "empty", "before the start", "backwards"],
)
def test_a_cut_stored_is_a_span_of_the_recording(span: str) -> None:
    with pytest.raises(ValueError, match="from one time to a later one"):
        Cut.model_validate_json(span)


def test_a_cut_holds_its_start_but_not_its_end() -> None:
    cut = Cut(start_s=10.0, end_s=20.0)

    assert (cut_at((cut,), 10.0), cut_at((cut,), 20.0)) == (cut, None)


def test_a_part_marked_backwards_is_cut_forwards() -> None:
    assert with_cut((), 30.0, 20.0, duration_s=100.0) == (Cut(start_s=20.0, end_s=30.0),)


def test_cuts_that_meet_or_lie_within_another_become_one() -> None:
    cuts = with_cut((), 10.0, 40.0, duration_s=100.0)
    cuts = with_cut(cuts, 20.0, 30.0, duration_s=100.0)
    cuts = with_cut(cuts, 40.0, 50.0, duration_s=100.0)

    assert cuts == (Cut(start_s=10.0, end_s=50.0),)


def _stored(*spans: tuple[float, float], duration_s: float = 100.0) -> RunInfo:
    return RunInfo.model_validate(
        {
            "id": "2026-11-26_09-30-00",
            "created": NOW,
            "duration_s": duration_s,
            "state": RecordingState.COMPLETE,
            "tracks": (),
            "cuts": [{"start_s": start, "end_s": end} for start, end in spans],
        }
    )


def test_cuts_written_by_hand_out_of_order_or_overlapping_are_read_as_one_each() -> None:
    info = _stored((50.0, 60.0), (1.0, 9.0), (2.0, 4.0))

    assert info.cuts == (Cut(start_s=1.0, end_s=9.0), Cut(start_s=50.0, end_s=60.0))


def test_a_cut_past_the_end_counts_only_within_the_recording() -> None:
    info = _stored((90.0, 1e9))

    assert within(info.cuts, info.duration_s) == (Cut(start_s=90.0, end_s=100.0),)
    assert within(info.cuts, 0.0) == ()
    assert within(info.cuts, 90.0) == ()
    assert with_cut(info.cuts, 10.0, 20.0, duration_s=100.0)[0] == Cut(start_s=10.0, end_s=20.0)


def test_including_a_span_takes_it_out_of_every_cut_it_touches() -> None:
    cuts = (Cut(start_s=0.0, end_s=10.0), Cut(start_s=20.0, end_s=30.0))

    assert without_span(cuts, 5.0, 25.0) == (
        Cut(start_s=0.0, end_s=5.0),
        Cut(start_s=25.0, end_s=30.0),
    )
    assert without_span(cuts, -1.0, 100.0) == ()
    assert without_span(cuts, 10.0, 20.0) == cuts
    assert without_span(cuts, 13.0, 17.0) == cuts
    assert without_span(cuts, 0.0, 5.0) == (Cut(start_s=5.0, end_s=10.0), cuts[1])
    assert without_span(cuts, 25.0, 30.0) == (cuts[0], Cut(start_s=20.0, end_s=25.0))
    assert without_span(cuts, 2.0, 4.0) == (
        Cut(start_s=0.0, end_s=2.0),
        Cut(start_s=4.0, end_s=10.0),
        Cut(start_s=20.0, end_s=30.0),
    )


def test_cuts_to_be_saved_are_joined_kept_within_the_recording_and_leave_some_of_it() -> None:
    cuts = (
        Cut(start_s=50.0, end_s=200.0),
        Cut(start_s=1.0, end_s=9.0),
        Cut(start_s=2.0, end_s=4.0),
    )

    assert saved_cuts(cuts, duration_s=100.0) == (
        Cut(start_s=1.0, end_s=9.0),
        Cut(start_s=50.0, end_s=100.0),
    )
    with pytest.raises(ValueError, match="Leave some of the recording"):
        saved_cuts((Cut(start_s=0.0, end_s=100.0),), duration_s=100.0)
