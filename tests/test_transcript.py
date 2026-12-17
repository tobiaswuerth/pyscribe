from fractions import Fraction
from typing import override

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pyscribe.domain.transcript import (
    SpeakerTurn,
    Transcript,
    Utterance,
    Word,
    assign_speakers,
    build_utterances,
    format_timestamp,
    format_transcript,
)


def w(start: float, end: float, text: str) -> Word:
    return Word(start=start, end=end, text=text)


def turn(start: float, end: float, speaker: str) -> SpeakerTurn:
    return SpeakerTurn(start=start, end=end, speaker=speaker)


def test_word_goes_to_speaker_with_largest_overlap() -> None:
    words = [w(0.9, 1.4, "Hallo")]
    turns = [turn(0.0, 1.0, "A"), turn(1.0, 3.0, "B")]

    assert assign_speakers(words, turns) == ["B"]


def test_word_in_a_gap_goes_to_nearest_turn() -> None:
    words = [w(2.1, 2.3, "ja"), w(4.6, 4.8, "nein")]
    turns = [turn(0.0, 2.0, "A"), turn(5.0, 6.0, "B")]

    assert assign_speakers(words, turns) == ["A", "B"]


def test_without_turns_nobody_is_assigned() -> None:
    assert assign_speakers([w(0, 1, "x")], []) == [None]


def test_unsorted_turns_are_handled() -> None:
    words = [w(0.1, 0.2, "a"), w(5.1, 5.2, "b")]
    turns = [turn(5.0, 6.0, "B"), turn(0.0, 1.0, "A")]

    assert assign_speakers(words, turns) == ["A", "B"]


def _brute_force(words: list[Word], turns: list[SpeakerTurn]) -> list[str | None]:
    result: list[str | None] = []
    for word in words:
        if not turns:
            result.append(None)
            continue

        def key(t: SpeakerTurn, word: Word = word) -> tuple[Fraction, Fraction, float, str]:
            start, end = Fraction(t.start), Fraction(t.end)
            overlap = min(Fraction(word.end), end) - max(Fraction(word.start), start)
            distance = max(start - Fraction(word.end), Fraction(word.start) - end, Fraction(0))
            return (-max(overlap, Fraction(0)), distance, t.start, t.speaker)

        result.append(min(turns, key=key).speaker)
    return result


spans = st.tuples(st.floats(0, 100, allow_nan=False), st.floats(0, 10, allow_nan=False)).map(
    lambda p: (p[0], p[0] + p[1])
)
words_st = st.lists(spans.map(lambda s: w(s[0], s[1], "x")), max_size=30)
turns_st = st.lists(
    st.tuples(spans, st.sampled_from(["A", "B", "C"])).map(lambda p: turn(p[0][0], p[0][1], p[1])),
    max_size=15,
)


@given(words_st, turns_st)
# Float subtraction rounds both distances to 3.0, though turn B ends nearer to the word.
@example([w(3.0, 3.0, "x")], [turn(0.0, 0.0, "A"), turn(0.0, 2.220446049250313e-16, "B")])
@example(
    [w(3.0, 3.0, "x")],
    [turn(0.0, 0.0, "A"), turn(0.0, 2.220446049250313e-16, "B"), turn(10.0, 20.0, "C")],
)
# All three cover the word: the first to start wins, and of those starting together the smaller
# name, though another ends later.
@example(
    [w(5.0, 8.0, "x")],
    [turn(0.0, 9.0, "C"), turn(0.0, 10.0, "A"), turn(0.0, 12.0, "B"), turn(1.0, 2.0, "D")],
)
@example([w(5.0, 8.0, "x")], [turn(0.0, 8.0, "B"), turn(1.0, 10.0, "A")])
@example([w(0.0, 1.0, "x")], [turn(5.0, 6.0, "B"), turn(5.0, 7.0, "A")])
def test_assignment_matches_brute_force_oracle(words: list[Word], turns: list[SpeakerTurn]) -> None:
    assert assign_speakers(words, turns) == _brute_force(words, turns)


def test_speakers_are_numbered_in_order_of_first_appearance() -> None:
    words = [w(0, 0.5, "Guten"), w(0.5, 1.0, "Tag."), w(1.2, 1.6, "Hallo"), w(1.6, 2.0, "du.")]
    speakers: list[str | None] = ["SPEAKER_07", "SPEAKER_07", "SPEAKER_02", "SPEAKER_02"]

    utterances = build_utterances(words, speakers)

    assert utterances == [
        Utterance(start=0, end=1.0, speaker="Speaker 1", text="Guten Tag."),
        Utterance(start=1.2, end=2.0, speaker="Speaker 2", text="Hallo du."),
    ]


@pytest.mark.parametrize("speaker", ["SPEAKER_03", None])
def test_a_single_voice_is_speaker_1(speaker: str | None) -> None:
    utterances = build_utterances([w(0, 1, "Hallo")], [speaker])

    assert [u.speaker for u in utterances] == ["Speaker 1"]


def test_long_pause_splits_an_utterance() -> None:
    words = [w(0, 1, "eins"), w(5, 6, "zwei")]

    utterances = build_utterances(words, [None, None], max_gap=1.5)

    assert [u.text for u in utterances] == ["eins", "zwei"]


def test_words_are_stripped_and_empty_words_dropped() -> None:
    utterances = build_utterances([w(0, 1, " Hallo "), w(1, 2, "  ")], [None, None])

    assert [u.text for u in utterances] == ["Hallo"]


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(3725.9) == "01:02:05"


def test_format_transcript() -> None:
    transcript = Transcript(
        utterances=(
            Utterance(start=3, end=5, speaker="Speaker 1", text="Hallo zusammen."),
            Utterance(start=65, end=70, speaker="Speaker 2", text="Grüezi."),
        ),
        model="test",
        language="de",
    )

    assert format_transcript(transcript) == (
        "[00:00:03] Speaker 1: Hallo zusammen.\n[00:01:05] Speaker 2: Grüezi.\n"
    )


def test_transcript_round_trips_through_json() -> None:
    transcript = Transcript(
        utterances=(Utterance(start=0, end=1, speaker="Mic", text="Ä ö ü ß 🎙"),),
        model="m",
        language="de",
    )

    assert Transcript.model_validate_json(transcript.model_dump_json()) == transcript


def test_words_without_text_make_no_utterances() -> None:
    assert build_utterances([w(0.0, 0.5, "  "), w(0.5, 1.0, "")], [None, "A"]) == []


def test_the_turn_overlapping_most_wins_even_if_another_ends_later() -> None:
    turns = [turn(0.0, 10.0, "A"), turn(1.0, 11.0, "B")]

    assert assign_speakers([w(0.5, 9.5, "x")], turns) == ["A"]


def test_a_long_turn_starting_well_before_the_word_still_counts() -> None:
    turns = [turn(0.0, 9.0, "B"), turn(1.5, 10.0, "A"), turn(20.0, 20.05, "C")]

    assert assign_speakers([w(2.0, 8.5, "x")], turns) == ["B"]


def test_without_overlap_the_nearest_turn_wins_even_if_it_starts_later() -> None:
    turns = [turn(3.0, 4.5, "A"), turn(5.2, 6.0, "B")]

    assert assign_speakers([w(5.0, 5.0, "x")], turns) == ["B"]


def _counted_turns(reads: list[str]) -> type[SpeakerTurn]:
    class CountedTurn(SpeakerTurn):
        @override
        def __getattribute__(self, name: str) -> object:
            if name in {"start", "end"}:
                reads.append(name)
            return super().__getattribute__(name)

    return CountedTurn


def test_each_word_compares_only_the_turns_near_it() -> None:
    reads: list[str] = []
    counted = _counted_turns(reads)
    turns = [counted(start=i, end=i + 0.5, speaker="AB"[i % 2]) for i in range(2_000)]
    words = [w(i + 0.1, i + 0.2, "x") for i in range(2_000)]

    speakers = assign_speakers(words, turns)

    assert speakers == ["AB"[i % 2] for i in range(2_000)]
    assert len(reads) <= 40 * len(words) + 10 * len(turns)


def test_one_long_turn_does_not_make_each_word_compare_every_turn_before_it() -> None:
    reads: list[str] = []
    counted = _counted_turns(reads)
    turns = [counted(start=i, end=i + 0.5, speaker="AB"[i % 2]) for i in range(2_000)]
    turns.append(counted(start=0.0, end=2_000.0, speaker="C"))  # music taken for a voice
    words = [w(i + 0.1, i + 0.2, "x") for i in range(2_000)]

    speakers = assign_speakers(words, turns)

    assert speakers == ["A"] + ["C"] * 1_999  # equal overlaps: the earlier start, then the name
    assert len(reads) <= 40 * len(words) + 10 * len(turns)
