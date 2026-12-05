import json
from datetime import UTC, datetime

import pytest

from pyscribe.domain.notes import (
    TITLE_MAX,
    RunNotes,
    Summary,
    clean_title,
    markdown_note,
    speaker_count,
    word_count,
)
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, Utterance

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

    assert note.count("\n## ") == 1  # only the Transcript heading
    assert note.startswith('---\ntitle: "Budget ## Injected --- tags: [evil]"\n')
    assert "# Budget ## Injected --- tags: [evil]\n" in note
    assert TITLE_MAX == 200
