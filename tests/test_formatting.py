import re
from datetime import UTC, datetime

import pytest

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, Utterance, format_duration
from pyscribe.ui.formatting import (
    count_label,
    format_bytes,
    remaining_text,
    stage_text,
    status_kind,
    status_text,
    transcript_html,
)

INFO = RunInfo(
    id="2026-11-26_09-30-00",
    created=datetime(2026, 11, 26, 9, 30, tzinfo=UTC),
    duration_s=1,
    state=RecordingState.COMPLETE,
    tracks=(),
)


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "0:00"), (59.9, "0:59"), (61, "1:01"), (3725, "1:02:05"), (-3, "0:00")],
)
def test_format_duration(seconds: float, text: str) -> None:
    assert format_duration(seconds) == text


def test_a_running_badge_names_its_stage_and_how_far_it_is() -> None:
    running = JobStatus(state=JobState.RUNNING, stage="Finding speakers", progress=0.9)

    assert status_text(INFO, running, recording=None) == "Finding speakers 90 %"
    assert status_text(
        INFO, running.model_copy(update={"stage_progress": 0.4}), recording=None
    ) == ("Finding speakers 40 %")


@pytest.mark.parametrize(
    ("info", "recording", "text"),
    [(INFO, RecorderState.RECORDING, "Recording"), (None, None, "Unreadable")],
)
def test_a_recording_or_an_unreadable_one_shows_that_over_its_running_job(
    info: RunInfo | None, recording: RecorderState | None, text: str
) -> None:
    running = JobStatus(state=JobState.RUNNING, stage="Transcribing", progress=0.5)

    assert status_text(info, running, recording=recording) == text


def test_a_job_that_has_reported_nothing_yet_is_starting() -> None:
    assert status_text(INFO, JobStatus(state=JobState.RUNNING), recording=None) == "Starting"
    assert stage_text(JobStatus(state=JobState.RUNNING)) == "Starting"


def test_a_stage_without_a_measure_shows_its_name_alone() -> None:
    status = JobStatus(state=JobState.RUNNING, stage="Loading speech model")

    assert stage_text(status) == "Loading speech model"
    assert status_text(INFO, status, recording=None) == "Loading speech model"


def test_a_stage_shows_how_far_it_is_and_its_time_left_when_known() -> None:
    stage = JobStatus(state=JobState.RUNNING, stage="Transcribing", progress=0.5)

    assert stage_text(stage) == "Transcribing \u00b7 50 %"
    assert stage_text(stage.model_copy(update={"stage_progress": 0.6, "remaining_s": 150.0})) == (
        "Transcribing \u00b7 60 % \u00b7 about 3 min left"
    )


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.0, "less than a minute left"),
        (59.0, "less than a minute left"),
        (60.0, "about 1 min left"),
        (89.0, "about 1 min left"),
        (3540.0, "about 59 min left"),
        (3600.0, "about 1 h left"),
        (4500.0, "about 1 h 15 min left"),
        (10 * 3600.0 + 59.0, "about 10 h 1 min left"),
    ],
)
def test_remaining_text(seconds: float, text: str) -> None:
    assert remaining_text(seconds) == text


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (JobStatus(state=JobState.QUEUED), "queued"),
        (JobStatus(state=JobState.RUNNING, stage="Finding speakers"), "transcribing"),
        (JobStatus(state=JobState.DONE), "transcribed"),
        (JobStatus(state=JobState.FAILED), "failed"),
        (JobStatus(state=JobState.CANCELLED), "aborted"),
    ],
)
def test_a_badge_is_coloured_by_the_state_of_its_job(status: JobStatus, kind: str) -> None:
    assert status_kind(INFO, status, recording=None) == kind


@pytest.mark.parametrize(
    ("info", "status", "recording", "text"),
    [
        (INFO, None, RecorderState.RECORDING, "Recording"),
        (INFO, None, RecorderState.PAUSED, "Paused"),
        (None, None, None, "Unreadable"),
        (INFO, None, None, "Recorded"),
        (INFO.model_copy(update={"state": RecordingState.INTERRUPTED}), None, None, "Interrupted"),
        (INFO, JobStatus(state=JobState.QUEUED), None, "Queued"),
        (INFO, JobStatus(state=JobState.DONE), None, "Transcribed"),
        (INFO, JobStatus(state=JobState.FAILED), None, "Failed"),
        (INFO, JobStatus(state=JobState.CANCELLED), None, "Aborted"),
    ],
)
def test_status_text(
    info: RunInfo | None,
    status: JobStatus | None,
    recording: RecorderState | None,
    text: str,
) -> None:
    assert status_text(info, status, recording=recording) == text


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "0 B"),
        (999, "999 B"),
        (1_000, "1.0 kB"),
        (1_500, "1.5 kB"),
        (999_949, "999.9 kB"),
        (999_950, "1.0 MB"),
        (999_950_000, "1.0 GB"),
        (12_345_678, "12.3 MB"),
        (2 * 10**9, "2.0 GB"),
        (3 * 10**12, "3.0 TB"),
        (4 * 10**15, "4000.0 TB"),
    ],
)
def test_format_bytes(size: int, text: str) -> None:
    assert format_bytes(size) == text


def test_transcript_html_escapes_text_and_colours_each_speaker() -> None:
    transcript = Transcript(
        utterances=(
            Utterance(start=1, end=2, speaker="Speaker 1", text="<b>Hallo</b> & tschüss"),
            Utterance(start=65, end=66, speaker="Speaker 2", text="Ja"),
            Utterance(start=70, end=71, speaker="Speaker 1", text="Gut"),
        ),
        model="m",
        language="de",
    )

    html = transcript_html(transcript)

    assert "&lt;b&gt;Hallo&lt;/b&gt; &amp; tschüss" in html
    assert html.count('class="spk spk-0"') == 2
    assert html.count('class="spk spk-1"') == 1
    assert '<span class="ts">00:01:05</span>' in html


def test_speakers_after_the_eighth_reuse_the_colours_from_the_first() -> None:
    utterances = tuple(
        Utterance(start=i, end=i + 1, speaker=f"Speaker {i + 1}", text="Ja") for i in range(9)
    )

    html = transcript_html(Transcript(utterances=utterances, model="m", language="de"))

    colours = re.findall(r'class="spk (spk-\d+)">Speaker', html)
    assert colours == [f"spk-{i}" for i in range(8)] + ["spk-0"]


@pytest.mark.parametrize(
    ("count", "noun", "text"),
    [
        (0, "word", "0 words"),
        (1, "word", "1 word"),
        (2, "word", "2 words"),
        (1202, "word", "1,202 words"),
        (1, "speaker", "1 speaker"),
        (3, "speaker", "3 speakers"),
    ],
)
def test_counts_say_one_word_not_one_words(count: int, noun: str, text: str) -> None:
    assert count_label(count, noun) == text
