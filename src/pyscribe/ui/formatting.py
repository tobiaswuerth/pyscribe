"""Small display helpers."""

from datetime import datetime

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo


def format_duration(seconds: float) -> str:
    total = max(int(seconds), 0)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def format_created(created: datetime) -> str:
    return created.astimezone().strftime("%d %b %Y, %H:%M")


def status_text(
    info: RunInfo | None, status: JobStatus | None, *, recording: RecorderState | None
) -> str:
    """Badge text of an entry; `recording` is the recorder's state if it is recording this one."""
    if recording is not None:
        return "Paused" if recording is RecorderState.PAUSED else "Recording"
    if info is None:
        return "Unreadable"
    if status is None:
        return "Interrupted" if info.state is RecordingState.INTERRUPTED else "Recorded"
    return {
        JobState.QUEUED: "Queued",
        JobState.RUNNING: "Transcribing",  # the progress bar under the badge shows how far
        JobState.DONE: "Transcribed",
        JobState.FAILED: "Failed",
        JobState.CANCELLED: "Aborted",
    }[status.state]
