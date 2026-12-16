from datetime import timedelta
from pathlib import Path

import pytest
from samples import NOW
from stage_views import stage_view

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.stages import (
    DELETE_AUDIO,
    EXPORT,
    RECORD,
    SUMMARIZE,
    TRANSCRIBE,
    stage_states,
)
from pyscribe.ui.control.views import RunDetails, RunView
from pyscribe.ui.view.step_text import Moment, Part, StepText, step_texts

TRANSCRIPT = Transcript(
    utterances=(Utterance(speaker="Speaker 1", start=0, end=1, text="Hallo"),),
    model="english-distil",
    language="en",
)
DETAILS = RunDetails(transcript=TRANSCRIPT, words=1202, speakers=2, audio_bytes=2_500)
UNTRANSCRIBED = RunDetails(transcript=None, words=0, speakers=0, audio_bytes=2_500)
SETTINGS = Settings(save_dir=Path("runs"))
AT_NOW = Moment(NOW, 0.0)


def _texts(
    view: RunView,
    details: RunDetails | None = DETAILS,
    settings: Settings = SETTINGS,
    moment: Moment = AT_NOW,
) -> tuple[StepText, ...]:
    return step_texts(view, stage_states(view, summarizing=False), details, settings, moment)


def test_a_fresh_recording_waits_for_its_transcript() -> None:
    texts = _texts(stage_view(), UNTRANSCRIBED)

    assert [t.name for t in texts] == [
        "Recorded",
        "Transcribe",
        "Summarize",
        "Export",
        "Delete audio",
    ]
    assert [t.detail for t in texts] == [
        (Part("", "1:00"),),
        (Part("", "Not yet"),),
        (Part("", "After the transcript"),),
        (Part("", "After the transcript"),),
        (Part("", "2.5 kB of audio"),),
    ]


def test_a_transcribed_recording_counts_its_speakers_and_words() -> None:
    texts = _texts(stage_view(transcribed=True))

    assert texts[TRANSCRIBE] == StepText(
        "Transcribed", (Part("group", "2"), Part("notes", "1,202 words"))
    )
    assert texts[SUMMARIZE].detail == (Part("", "Up next"),)
    assert texts[EXPORT].detail == (Part("", "Transcript only"),)


def test_a_summarized_and_saved_recording_says_when_and_where() -> None:
    texts = _texts(stage_view(transcribed=True, summary=True, exported=True))

    assert texts[SUMMARIZE] == StepText("Summarized", (Part("", "26 Nov, 09:30"),))
    assert texts[EXPORT] == StepText("Exported", (Part("", "Saved in notes"),))


def test_a_running_transcription_shows_how_far_and_how_long() -> None:
    status = JobStatus(state=JobState.RUNNING, progress=0.64, remaining_s=180)

    texts = _texts(stage_view(status=status), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribing", (Part("", "64% \u00b7 3 min left"),))


def test_a_failed_transcription_keeps_its_name_and_tells_the_first_line_of_why() -> None:
    status = JobStatus(state=JobState.FAILED, error="Out of GPU memory\nTry the processor.")

    texts = _texts(stage_view(status=status), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribe", (Part("", "Out of GPU memory"),))


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (None, "Failed"),
        ("", "Failed"),
        ("\n \nOut of memory\nClose other programs.", "Out of memory"),
    ],
)
def test_a_failed_transcription_says_why_or_at_least_that_it_failed(
    error: str | None, shown: str
) -> None:
    status = JobStatus(state=JobState.FAILED, error=error)

    texts = _texts(stage_view(status=status), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribe", (Part("", shown),))


def test_a_queued_transcription_waits_its_turn() -> None:
    texts = _texts(stage_view(status=JobStatus(state=JobState.QUEUED)), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribe", (Part("", "Queued"),))


def test_a_running_transcription_shows_100_percent_only_once_done() -> None:
    status = JobStatus(state=JobState.RUNNING, progress=0.996)

    texts = _texts(stage_view(status=status), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribing", (Part("", "99%"),))


@pytest.mark.parametrize(
    ("before_due", "text"),
    [
        (timedelta(hours=1), "Automatic today"),
        (timedelta(hours=25), "Automatic tomorrow"),
        (timedelta(days=2, hours=1), "Automatic in 2 days"),
        (-timedelta(minutes=1), "Deleted soon"),
    ],
)
def test_the_audio_rule_counts_calendar_days_to_its_deletion(
    before_due: timedelta, text: str
) -> None:
    settings = SETTINGS.model_copy(update={"delete_audio_after": "7d"})
    moment = Moment(NOW + timedelta(days=7) - before_due, 0.0)

    texts = _texts(stage_view(transcribed=True), DETAILS, settings, moment)

    assert texts[DELETE_AUDIO].detail == (("", text),)


def test_an_aborted_transcription_says_so() -> None:
    texts = _texts(stage_view(job=JobState.CANCELLED), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribe", (Part("", "Aborted"),))


def test_an_interrupted_recording_says_it_was_cut_off() -> None:
    texts = _texts(stage_view(state=RecordingState.INTERRUPTED), UNTRANSCRIBED)

    assert texts[RECORD] == StepText("Recorded", (Part("", "1:00 \u00b7 Interrupted"),))


@pytest.mark.parametrize(
    ("recording", "name"),
    [(RecorderState.RECORDING, "Recording"), (RecorderState.PAUSED, "Paused")],
)
def test_a_live_recording_shows_its_clock_and_what_follows(
    recording: RecorderState, name: str
) -> None:
    settings = SETTINGS.model_copy(update={"auto_summarize": True, "delete_audio_after": "7d"})

    texts = _texts(stage_view(recording=recording), None, settings, Moment(NOW, 751))

    assert [(t.name, t.detail) for t in texts] == [
        (name, (Part("", "12:31"),)),
        ("Transcribe", (Part("", "Automatic on stop"),)),
        ("Summarize", (Part("", "Automatic"),)),
        ("Export", (Part("", "After the summary"),)),
        ("Delete audio", (Part("", "After 7 days"),)),
    ]


@pytest.mark.parametrize(
    ("days_later", "text"),
    [(2, "Automatic in 5 days"), (6, "Automatic tomorrow"), (7, "Deleted soon")],
)
def test_the_audio_rule_counts_down_to_its_deletion(days_later: int, text: str) -> None:
    settings = SETTINGS.model_copy(update={"delete_audio_after": "7d"})
    later = Moment(NOW + timedelta(days=days_later), 0.0)

    texts = _texts(stage_view(transcribed=True), DETAILS, settings, later)

    assert texts[DELETE_AUDIO].detail == (("", text),)


def test_deleted_audio_keeps_the_notes() -> None:
    texts = _texts(stage_view(transcribed=True, audio_deleted=True))

    assert texts[DELETE_AUDIO] == StepText("Audio deleted", (Part("", "Notes kept"),))


def test_audio_kept_by_the_rule_says_how_much_there_is() -> None:
    texts = _texts(stage_view(transcribed=True))

    assert texts[DELETE_AUDIO] == StepText("Delete audio", (Part("", "2.5 kB of audio"),))


def test_audio_that_goes_after_the_transcription_is_due_once_transcribed() -> None:
    settings = SETTINGS.model_copy(update={"delete_audio_after": "transcript"})

    texts = _texts(stage_view(transcribed=True), DETAILS, settings)
    live = _texts(stage_view(recording=RecorderState.RECORDING), None, settings)

    assert texts[DELETE_AUDIO] == StepText("Delete audio", (Part("", "Deleted soon"),))
    assert live[DELETE_AUDIO] == StepText("Delete audio", (Part("", "After the transcription"),))


@pytest.mark.parametrize(
    ("rule", "label", "reached"),
    [
        ("summary", "After the summary", stage_view(transcribed=True, summary=True)),
        ("export", "After the export", stage_view(transcribed=True, exported=True)),
    ],
)
def test_audio_that_goes_after_the_summary_or_the_export_waits_for_it(
    rule: str, label: str, reached: RunView
) -> None:
    settings = SETTINGS.model_copy(update={"delete_audio_after": rule})

    waiting = _texts(stage_view(transcribed=True), DETAILS, settings)
    done = _texts(reached, DETAILS, settings)

    assert waiting[DELETE_AUDIO] == StepText("Delete audio", (Part("", label),))
    assert done[DELETE_AUDIO] == StepText("Delete audio", (Part("", "Deleted soon"),))


def test_a_recording_that_cannot_be_read_says_so_and_keeps_its_audio_unnamed() -> None:
    texts = _texts(stage_view(readable=False), None)

    assert texts[RECORD] == StepText("Record", (Part("", "Unreadable"),))
    assert texts[DELETE_AUDIO] == StepText("Delete audio", (Part("", "Kept"),))


def test_a_transcript_that_cannot_be_read_counts_nothing() -> None:
    texts = _texts(stage_view(transcribed=True), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribed", ())


def test_a_recording_without_audio_cannot_be_transcribed() -> None:
    texts = _texts(stage_view(audio_deleted=True), UNTRANSCRIBED)

    assert texts[TRANSCRIBE] == StepText("Transcribe", (Part("", "No audio"),))
    assert texts[DELETE_AUDIO] == StepText("Audio deleted", (Part("", "Notes kept"),))


def test_a_summary_being_written_says_so() -> None:
    view = stage_view(transcribed=True)

    texts = step_texts(view, stage_states(view, summarizing=True), DETAILS, SETTINGS, AT_NOW)

    assert texts[SUMMARIZE] == StepText("Summarizing", (Part("", "Writing the summary"),))


def test_a_live_recording_with_nothing_automatic_waits_for_the_user() -> None:
    texts = _texts(stage_view(recording=RecorderState.RECORDING), None)

    assert texts[TRANSCRIBE].detail == (Part("", "Automatic on stop"),)
    assert texts[SUMMARIZE].detail == (Part("", "After the transcript"),)
    assert texts[DELETE_AUDIO].detail == (Part("", "Never"),)

    manual = SETTINGS.model_copy(
        update={
            "transcription": SETTINGS.transcription.model_copy(update={"auto_transcribe": False})
        }
    )
    assert _texts(stage_view(recording=RecorderState.RECORDING), None, manual)[
        TRANSCRIBE
    ].detail == (Part("", "After the recording"),)


@pytest.mark.parametrize("job", [JobState.FAILED, JobState.CANCELLED, JobState.RUNNING])
def test_audio_the_rule_must_keep_for_another_try_counts_no_days(job: JobState) -> None:
    settings = SETTINGS.model_copy(update={"delete_audio_after": "7d"})

    texts = _texts(stage_view(transcribed=True, job=job), DETAILS, settings)

    assert texts[DELETE_AUDIO] == StepText("Delete audio", (Part("", "2.5 kB of audio"),))


def test_audio_of_a_recording_not_yet_transcribed_is_not_counted_down() -> None:
    settings = SETTINGS.model_copy(update={"delete_audio_after": "7d"})

    texts = _texts(stage_view(), UNTRANSCRIBED, settings)

    assert texts[DELETE_AUDIO] == StepText("Delete audio", (Part("", "2.5 kB of audio"),))
