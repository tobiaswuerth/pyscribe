import re
from datetime import UTC, datetime

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pyscribe.domain.notes import Summary, text_note
from pyscribe.domain.runs import RecordingState, RunInfo

NOON = datetime(2026, 11, 26, 12, tzinfo=UTC)
INFO = RunInfo(
    id="2026-11-26_09-30-00",
    created=NOON,
    duration_s=60.0,
    state=RecordingState.COMPLETE,
    tracks=(),
)
LINE = 400_000
MARKS = (
    r"\*\*(?=\S)(.+?)(?<=\S)\*\*",
    r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)",
    r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])",
    r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)",
)


def _plain(markdown: str) -> str:
    summary = Summary(markdown=f"## Summary\n\n{markdown}", model="haiku", created=NOON)
    note = text_note(title="Call", info=INFO, transcript=None, summary=summary)
    [_, _, text] = note.removesuffix("\n\nTranscript\n\nNot transcribed yet.\n").split("\n\n", 2)
    return text


@pytest.mark.parametrize(
    ("start", "unit", "rest"),
    [
        ("", "**a ", "a"),
        ("", "__a ", "a"),
        ("", "*a ", "a"),
        ("", "_a ", "a"),
        ("", "`a", ""),
        ("https://", "*", "a"),
        ("https://a", "_", "a b"),
    ],
)
def test_a_long_line_of_marks_that_nothing_closes_ends_within_the_time_limit(
    start: str, unit: str, rest: str
) -> None:
    line = start + unit * (LINE // len(unit)) + rest

    assert _plain(line) == line


@given(st.text(alphabet="ab *_\n", max_size=60))
@example("**a ** b**")
@example("**a **b** c")
@example("a ** b **a**")
@example("a __ b __a__ c")
@example("__a __b__ c")
@example("**a\n**b**")
def test_marks_are_dropped_as_the_simplest_patterns_drop_them(marked: str) -> None:
    expected = markdown = f"x{marked}x"
    for pattern in MARKS:
        expected = re.sub(pattern, r"\1", expected)

    assert _plain(markdown) == expected


@given(st.builds(str.__add__, st.sampled_from("a*_"), st.text(alphabet="a*_ ", max_size=19)))
@example("***")
@example("a**b** c")
def test_an_address_keeps_its_marks_up_to_the_last_ones(rest: str) -> None:
    markdown = f"x https://{rest}"
    simplest = re.search(r"https?://\S+?(?=[*_]*(?:\s|\Z))", markdown)

    assert simplest is not None
    assert simplest.group() in _plain(markdown)
