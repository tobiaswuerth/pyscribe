import json
import re
from datetime import UTC, datetime

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pyscribe.domain.notes import (
    EXPORTS_KEPT,
    NAME_TITLE_MAX,
    Export,
    RunNotes,
    Summary,
    clean_title,
    markdown_note,
    note_file_name,
    note_recording,
    numbered_note,
    text_note,
)
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, Utterance, speaker_count, word_count

INFO = RunInfo(
    id="2026-11-26_09-30-00",
    created=datetime(2026, 11, 26, 9, 30, tzinfo=UTC),
    duration_s=3725,
    state=RecordingState.COMPLETE,
    tracks=(),
)
TRANSCRIPT = Transcript(
    utterances=(
        Utterance(start=1, end=4, speaker="Speaker 1", text="Grüezi mitenand, los geht's."),
        Utterance(start=65, end=70, speaker="Speaker 2", text="Danke."),
    ),
    model="german-turbo",
    language="de",
)
SUMMARY = Summary(
    markdown="- Kick-off agreed.",
    model="haiku",
    created=datetime(2026, 11, 26, 11, 0, tzinfo=UTC),
)


def test_counts_words_and_speakers() -> None:
    assert word_count(TRANSCRIPT) == 5
    assert speaker_count(TRANSCRIPT) == 2


def test_markdown_note_has_front_matter_summary_and_transcript() -> None:
    note = markdown_note(title='Sync: "Q4" plan', info=INFO, transcript=TRANSCRIPT, summary=SUMMARY)

    assert note == (
        "---\n"
        'title: "Sync: \\"Q4\\" plan"\n'
        "date: 2026-11-26T09:30:00+00:00\n"
        'duration: "1:02:05"\n'
        'recording: "2026-11-26_09-30-00"\n'
        "speakers: 2\n"
        "words: 5\n"
        'language: "de"\n'
        'model: "german-turbo"\n'
        "tags: [pyscribe, transcript]\n"
        "---\n"
        "\n"
        '# Sync: "Q4" plan\n'
        "\n"
        "## Summary\n"
        "\n"
        "- Kick-off agreed.\n"
        "\n"
        "## Transcript\n"
        "\n"
        "**Speaker 1** · 00:00:01\n"
        "Grüezi mitenand, los geht's.\n"
        "\n"
        "**Speaker 2** · 00:01:05\n"
        "Danke.\n"
    )


def _summary(markdown: str) -> Summary:
    return SUMMARY.model_copy(update={"markdown": markdown})


def test_a_summary_that_has_its_own_heading_is_not_given_a_second_one() -> None:
    summary = _summary("\n## Zusammenfassung\n\nÜbersicht.\n\n## Decisions\n\n- Go.\n")

    note = markdown_note(title="Call", info=INFO, transcript=None, summary=summary)

    assert note.split("\n# Call\n")[1] == (
        "\n"
        "## Zusammenfassung\n"
        "\n"
        "Übersicht.\n"
        "\n"
        "## Decisions\n"
        "\n"
        "- Go.\n"
        "\n"
        "## Transcript\n"
        "\n"
        "Not transcribed yet.\n"
    )
    assert "## Summary" not in note


@pytest.mark.parametrize("markdown", ["#hashtag talk", "Kick-off agreed.\n\n## Later"])
def test_a_summary_without_a_heading_at_its_start_is_given_one(markdown: str) -> None:
    note = markdown_note(title="Call", info=INFO, transcript=None, summary=_summary(markdown))

    assert f"## Summary\n\n{markdown}\n\n## Transcript" in note


def test_a_note_without_transcript_or_summary_says_so() -> None:
    note = markdown_note(title="Call", info=INFO, transcript=None, summary=None)

    assert "## Summary" not in note
    assert "speakers:" not in note
    assert note.endswith("## Transcript\n\nNot transcribed yet.\n")


def test_a_text_note_without_a_transcript_says_so_in_plain_text() -> None:
    note = text_note(
        title="Call", info=INFO, transcript=None, summary=_summary("## Plan\n\n**Go**.")
    )

    assert note.startswith("Call\n")
    assert "Plan\n\nGo." in note
    assert note.endswith("\n\nTranscript\n\nNot transcribed yet.\n")


@pytest.mark.parametrize(
    ("markdown", "plain"),
    [
        ("**Go** and __stay__.", "Go and stay."),
        ("Call `__init__` with `**kwargs`.", "Call `__init__` with `**kwargs`."),
        ("A snake__case__name stays.", "A snake__case__name stays."),
        ("Call snake__case__ now.", "Call snake__case__ now."),
        ("A __dunder__method stays.", "A __dunder__method stays."),
        ("```sh\n# install\npip install **x**\n```", "```sh\n# install\npip install **x**\n```"),
        ("## Plan\n\n~~~\n## kept\n~~~\n\n### Next", "Plan\n\n~~~\n## kept\n~~~\n\nNext"),
        ("*Soon* and _later_, ***now***.", "Soon and later, now."),
        ("**All *of* it**", "All of it"),
        ("2*3*4, a snake_case_name, 2 * 3", "2*3*4, a snake_case_name, 2 * 3"),
        ("* one\n* two", "* one\n* two"),
        ("Type ` to quote.\n\n**Bold** and `code`.", "Type ` to quote.\n\nBold and `code`."),
        ("x*y* and *z*", "x*y* and z"),
        ("see *a*b and *c*", "see *a*b and c"),
        ("x_y_ and _z_", "x_y_ and z"),
        ("see _a_b and _c_", "see _a_b and c"),
        ("5 ** 2 = 25 and 3 ** 2 = 9", "5 ** 2 = 25 and 3 ** 2 = 9"),
        ("Run `a\n# b\n` now.", "Run `a\n# b\n` now."),
        ("````\n```\n*a*\n```\n````", "````\n```\n*a*\n```\n````"),
        ("**Go**\n\n```\n*a* __b__", "Go\n\n```\n*a* __b__"),
        ("- item\n  ```\n  a *b* c\n  ```", "- item\n  ```\n  a *b* c\n  ```"),
        ("A`b`# c", "A`b`# c"),
        (
            "See http://a.com/_x_/y and https://a.com/*z*/q.",
            "See http://a.com/_x_/y and https://a.com/*z*/q.",
        ),
        ("**Read https://a.com/x**", "Read https://a.com/x"),
        ("```\n*a*\n````\n\n**b**", "```\n*a*\n````\n\nb"),
        ("- item\n  ```\n  a *b*\n\n  c *d*\n  ```", "- item\n  ```\n  a *b*\n\n  c *d*\n  ```"),
    ],
)
def test_a_text_note_drops_the_marks_of_markdown_but_not_its_code(
    markdown: str, plain: str
) -> None:
    note = text_note(title="Call", info=INFO, transcript=None, summary=_summary(markdown))

    assert f"\n\n{plain}\n\nTranscript" in note


_MARKDOWN = st.text(alphabet="ab1 *_`#~\n\ue000", max_size=60)


@given(_MARKDOWN)
@example("Type ` to quote.\n\n**a** `b`")
def test_a_text_note_drops_marks_only_never_words(markdown: str) -> None:
    summary = markdown + "x"
    head = text_note(title="T", info=INFO, transcript=None, summary=None)
    note = text_note(title="T", info=INFO, transcript=None, summary=_summary(summary))

    shown = note.removesuffix(head.split("\n\n", 1)[1])[len(head.split("\n\n", 1)[0]) :]
    letters = [c for c in shown if c.isalnum()]
    words = [c for c in summary if c.isalnum()]
    assert letters[len(letters) - len(words) :] == words
    assert letters[: len(letters) - len(words)] in ([], list("Summary"))


def test_a_note_saved_again_in_its_place_is_listed_once_and_last() -> None:
    first = Export(folder="A", file="x.md", at=datetime(2026, 11, 26, tzinfo=UTC))
    other = first.model_copy(update={"folder": "B"})
    again = first.model_copy(update={"at": datetime(2026, 11, 27, tzinfo=UTC)})

    notes = RunNotes().with_export(first).with_export(other).with_export(again)

    assert notes.exports == (other, again)
    assert notes.exported == again


def test_only_the_latest_saved_notes_are_kept() -> None:
    exports = [
        Export(folder="A", file=f"{n}.md", at=datetime(2026, 11, 26, tzinfo=UTC))
        for n in range(EXPORTS_KEPT + 1)
    ]
    notes = RunNotes()
    for export in exports:
        notes = notes.with_export(export)

    assert notes.exports == tuple(exports[1:])
    assert RunNotes().exported is None


def test_notes_default_to_no_title_and_no_summary() -> None:
    assert RunNotes() == RunNotes(title=None, summary=None)


def _front_matter(note: str) -> dict[str, str]:
    block = note.split("---\n")[1]
    return dict(line.split(": ", 1) for line in block.splitlines())


@pytest.mark.parametrize(
    ("value", "key"),
    [
        ("x\ninjected: true", "model"),
        ("org/name: v3", "model"),
        ("[a", "model"),
        ("no", "language"),
        ("x\ninjected: true", "language"),
    ],
)
def test_front_matter_values_are_json_string_literals(value: str, key: str) -> None:
    transcript = TRANSCRIPT.model_copy(update={key: value})

    front = _front_matter(
        markdown_note(title="Call", info=INFO, transcript=transcript, summary=None)
    )

    assert front[key] == json.dumps(value, ensure_ascii=False)
    assert json.loads(front[key]) == value
    assert set(front) == {
        "title",
        "date",
        "duration",
        "recording",
        "speakers",
        "words",
        "language",
        "model",
        "tags",
    }


def test_clean_title_makes_one_line_without_control_characters() -> None:
    dirty = "Budget" + chr(10) + "## Injected" + chr(127) + chr(133) + "  heading" + chr(0)

    assert clean_title(dirty) == "Budget ## Injected heading"
    assert clean_title(" " + chr(127) + " ") == ""


def test_the_note_heading_and_front_matter_use_the_clean_title() -> None:
    note = markdown_note(
        title="Budget\n## Injected\n\n---\ntags: [evil]",
        info=INFO,
        transcript=None,
        summary=None,
    )

    assert note.count("\n## ") == 1
    assert note.startswith('---\ntitle: "Budget ## Injected --- tags: [evil]"\n')
    assert "# Budget ## Injected --- tags: [evil]\n" in note


NOON = datetime(2026, 11, 26, 12).astimezone()
"""Noon where the tests run: 26 November in every time zone."""


def test_a_note_file_is_named_by_its_date_and_title() -> None:
    assert note_file_name("Weekly sync: Q4 plan?", NOON) == "20261126 - Weekly sync Q4 plan.md"


def test_a_title_made_only_of_characters_a_file_name_cannot_hold_leaves_the_date() -> None:
    assert note_file_name('<>:"/\\|?*', NOON) == "20261126.md"


_UNSAFE = re.compile(r'[<>:"/\\|?*#^\[\]\x00-\x1f\x7f\u200e\u200f\u202a-\u202e\u2066-\u2069]')
NAME_BYTES_MAX = 200
"""What a note's file name may take, numbered " (99)" too, so that the temporary name of its
atomic write (14 more) stays within the 255 bytes (Linux, macOS) or units (Windows) of a name."""


@given(st.text(max_size=400))
@example("Plan v2.")  # Windows drops a trailing dot, so the file would not be found again
@example("Quarterly planning " * 20)
@example("\U0001f600" * 130)  # each emoji is 4 bytes in UTF-8, 2 units in UTF-16
@example("\u5408\u540c" * 70)  # 3 bytes each in UTF-8
@example("Plan \u202egpj.exe")  # a right-to-left override would show the name reversed
def test_any_title_gives_a_name_that_every_system_and_obsidian_accept(title: str) -> None:
    name = note_file_name(title, NOON)

    stem = name.removesuffix(".md")
    assert name.endswith(".md")
    assert stem.startswith("20261126")
    assert not _UNSAFE.search(name)
    assert stem == stem.rstrip(" .")  # Windows drops trailing dots and spaces
    assert len(stem) <= len("20261126 - ") + NAME_TITLE_MAX
    assert len(numbered_note(name, 99).encode("utf-8")) <= NAME_BYTES_MAX
    assert stem == " ".join(stem.split())


def test_a_note_names_the_recording_it_was_made_of() -> None:
    note = markdown_note(title="Call", info=INFO, transcript=None, summary=None)

    assert note_recording(note) == INFO.id
    assert note_recording("# My own note\n\nrecording: elsewhere\n") is None
    assert note_recording('---\ntitle: "Mine"\n---\nrecording: "2026-11-26_09-30-00"\n') is None
    assert note_recording('---\nrecording: "unclosed\n---\n') is None
    assert note_recording('---\nrecording: "a" and "b"\n---\n') is None


def test_a_note_whose_properties_another_program_wrote_anew_still_names_its_recording() -> None:
    note = markdown_note(title="Call", info=INFO, transcript=None, summary=None)
    without_quotes = note.replace(f'"{INFO.id}"', INFO.id)

    assert without_quotes != note
    assert note_recording(without_quotes) == INFO.id
    assert note_recording("---\nrecording: a and b\n---\n") is None
    assert note_recording("---\nrecording: \n---\n") is None


def test_a_numbered_note_keeps_its_date_title_and_extension() -> None:
    assert numbered_note("20261126 - Weekly.md", 2) == "20261126 - Weekly (2).md"


def test_archiving_is_kept_with_the_notes() -> None:
    notes = RunNotes(title="Old", archived=True)

    assert RunNotes.model_validate_json(notes.model_dump_json()).archived
    assert not RunNotes().archived
