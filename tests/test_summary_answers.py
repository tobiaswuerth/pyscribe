import pytest

from pyscribe.summary.prompt import Notes, SummaryError, read_answer


@pytest.mark.parametrize("start", ['{"a":', ""], ids=["in-an-object", "alone"])
def test_an_answer_nested_too_deep_is_reported_not_crashed_on(start: str) -> None:
    with pytest.raises(SummaryError, match="Pi answered without a title"):
        read_answer(start + "[" * 100_000, label="Pi")


def test_an_answer_with_a_number_too_long_to_read_is_reported_not_crashed_on() -> None:
    with pytest.raises(SummaryError, match="Pi answered without a title"):
        read_answer('{"title": ' + "1" * 5000 + "}", label="Pi")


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


NOTES = "# Plan\n\n## Summary\n\nRun it:\n\n```sh\nmake\n```\n\nDone."
OBJECT = '{\n  "title": "Plan",\n  "summary_markdown": "## Summary"\n}'
IN_MARKDOWN = Notes("Plan", NOTES.removeprefix("# Plan\n\n"))
IN_AN_OBJECT = Notes("Plan", "## Summary")


@pytest.mark.parametrize(
    ("answer", "notes"),
    [
        (f"Here are the notes:\n\n```markdown\n{NOTES}\n```", IN_MARKDOWN),
        (f"Here are the notes:\n\n```markdown\n{NOTES}\n```\n\nAnything else?", IN_MARKDOWN),
        (f"```markdown\n{NOTES}\n```\n\nAnything else?", IN_MARKDOWN),
        (f"```\nThe notes:\n{NOTES}\n```", IN_MARKDOWN),
        (f"As asked, without:\n```\nnames\n```\n{NOTES}", IN_MARKDOWN),
        (f"Here are the notes:\n\n{NOTES}", IN_MARKDOWN),
        (f"Here is the JSON:\n```json\n{OBJECT}\n```", IN_AN_OBJECT),
        (f"Here is the JSON:\n{OBJECT}\nAnything else?", IN_AN_OBJECT),
        (f'With "title" in {{braces}}:\n{OBJECT}', IN_AN_OBJECT),
        ("```markdown\n# Plan\nRun:\n```sh\nmake", Notes("Plan", "Run:\n```sh\nmake")),
        ("# Plan\n```sh\n# build\nmake\n```", Notes("Plan", "```sh\n# build\nmake\n```")),
        ('{"a": 1}\n# Plan\nText', Notes("Plan", "Text")),
        ("# Plan\n{}", Notes("Plan", "{}")),
        ("{braces}\n# Plan\nText", Notes("Plan", "Text")),
        ("{}[]\n# Plan\nText", Notes("Plan", "Text")),
    ],
)
def test_the_words_of_a_model_around_its_answer_are_left_out(answer: str, notes: Notes) -> None:
    assert read_answer(answer, label="Pi") == notes


def test_a_summary_with_a_title_alone_is_named_as_from_its_tool() -> None:
    with pytest.raises(SummaryError, match=r"^Pi returned an empty summary; try again\.$"):
        read_answer("# Plan\n\n", label="Pi")
