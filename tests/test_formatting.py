from datetime import UTC, datetime

import pytest

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.ui.formatting import format_duration, status_text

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


def test_running_badge_does_not_carry_a_percentage_that_would_go_stale() -> None:
    running = JobStatus(state=JobState.RUNNING, progress=0.42)

    assert status_text(INFO, running, recording=None) == "Transcribing"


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
