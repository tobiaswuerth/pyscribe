import re
from datetime import UTC, datetime

import pytest

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, Utterance, format_duration
from pyscribe.ui.formatting import (
    count_label,
    format_bytes,
    number_word,
    percent,
    remaining_figure,
    remaining_text,
    stage_text,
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


def test_a_job_that_has_reported_nothing_yet_is_starting() -> None:
    assert stage_text(JobStatus(state=JobState.RUNNING)) == "Starting"


def test_a_stage_without_a_measure_shows_its_name_alone() -> None:
    status = JobStatus(state=JobState.RUNNING, stage="Loading speech model")

    assert stage_text(status) == "Loading speech model"


def test_a_stage_shows_how_far_it_is_and_its_time_left_when_known() -> None:
    stage = JobStatus(state=JobState.RUNNING, stage="Transcribing", progress=0.5)

    assert stage_text(stage) == "Transcribing \u00b7 50%"
    assert stage_text(stage.model_copy(update={"stage_progress": 0.6, "remaining_s": 150.0})) == (
        "Transcribing \u00b7 60% \u00b7 about 3 min left"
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
    ("seconds", "figure"),
    [(30.0, "less than a minute"), (150.0, "3 min"), (3600.0, "1 h"), (4500.0, "1 h 15 min")],
)
def test_remaining_figure_has_no_wording_around_it(seconds: float, figure: str) -> None:
    assert remaining_figure(seconds) == figure


@pytest.mark.parametrize(
    ("number", "word"), [(0, "zero"), (8, "eight"), (9, "nine"), (10, "10"), (-1, "-1")]
)
def test_small_numbers_are_spelled_out_and_larger_ones_are_not(number: int, word: str) -> None:
    assert number_word(number) == word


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
    assert '<span class="ts">1:05</span>' in html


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


@pytest.mark.parametrize(
    ("fraction", "shown"),
    [
        (0.0, "0%"),
        (0.29, "29%"),
        (0.57, "57%"),
        (0.996, "99%"),
        (0.9999999999, "99%"),
        (1.0, "100%"),
    ],
)
def test_a_percentage_reaches_100_only_when_done(fraction: float, shown: str) -> None:
    assert percent(fraction) == shown
