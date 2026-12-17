import itertools
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.cuts import Cut, cut_at, cut_length, kept_transcript, with_cut, without_cut
from pyscribe.domain.transcript import Transcript, Utterance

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
    assert cut_length(cuts) == 45.0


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


def test_a_cut_is_restored_by_any_time_within_it() -> None:
    cuts = with_cut(with_cut((), 10.0, 20.0, duration_s=100.0), 40.0, 50.0, duration_s=100.0)

    assert cut_at(cuts, 15.0) == Cut(start_s=10.0, end_s=20.0)
    assert cut_at(cuts, 30.0) is None
    assert without_cut(cuts, 45.0) == (Cut(start_s=10.0, end_s=20.0),)
    assert without_cut(cuts, 30.0) == cuts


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
    assert cut_length(cuts) < HOUR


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
