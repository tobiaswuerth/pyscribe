"""What a summarizer answers, read as notes: a title and a summary, or what is wrong with it."""

import sys
from pathlib import Path

import pytest

from pyscribe.summary.prompt import Notes, SummaryError, read_answer

FAKE = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


@pytest.mark.parametrize("start", ['{"a":', ""], ids=["in-an-object", "alone"])
def test_an_answer_nested_too_deep_is_reported_not_crashed_on(start: str) -> None:
    with pytest.raises(SummaryError, match="Pi answered without a title"):
        read_answer(start + "[" * 100_000, label="Pi")


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ("```", r"Pi answered without a title, which comes first as a '# ' heading: ```"),
        ("```markdown\n```", r"Pi returned an empty summary; try again\."),
        ('{"title": "", "summary_markdown": "Text"}', r"Pi returned an empty summary; try again\."),
        ('{"title": ["T"], "summary_markdown": "Text"}', r"Pi returned an unexpected answer"),
    ],
)
def test_an_answer_without_notes_says_what_is_missing(answer: str, error: str) -> None:
    with pytest.raises(SummaryError, match=error):
        read_answer(answer, label="Pi")


def test_the_summary_is_everything_under_the_title() -> None:
    assert read_answer("# T\n## Summary\nText", label="Pi") == Notes("T", "## Summary\nText")


def test_a_summary_with_a_title_alone_is_named_as_from_its_tool() -> None:
    with pytest.raises(SummaryError, match=r"^Pi returned an empty summary; try again\.$"):
        read_answer("# Plan\n\n", label="Pi")
