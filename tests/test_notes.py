from datetime import UTC, datetime

from pyscribe.domain.notes import RunNotes, Summary, markdown_note, speaker_count, word_count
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
        "language: de\n"
        "model: german-turbo\n"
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


def test_a_note_without_transcript_or_summary_says_so() -> None:
    note = markdown_note(title="Call", info=INFO, transcript=None, summary=None)

    assert "## Summary" not in note
    assert "speakers:" not in note
    assert note.endswith("## Transcript\n\nNot transcribed yet.\n")


def test_notes_default_to_no_title_and_no_summary() -> None:
    assert RunNotes() == RunNotes(title=None, summary=None)
