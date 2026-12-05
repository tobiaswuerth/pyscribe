"""Small display helpers."""

import html
from datetime import datetime

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, format_timestamp
from pyscribe.ui.theme import SPEAKER_COLOURS


def format_created(created: datetime) -> str:
    return created.astimezone().strftime("%d %b %Y, %H:%M")


def running_text(progress: float) -> str:
    """Badge text of a running job; the window updates it as the job advances."""
    return f"Transcribing {round(progress * 100)} %" if progress > 0 else "Transcribing"


def stage_text(status: JobStatus) -> str:
    """Name the stage a job is in, with how far it is once that is known."""
    return (
        f"{status.stage} ({round(status.progress * 100)} %)"
        if status.progress > 0
        else status.stage
    )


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
        JobState.RUNNING: running_text(status.progress),
        JobState.DONE: "Transcribed",
        JobState.FAILED: "Failed",
        JobState.CANCELLED: "Aborted",
    }[status.state]


def count_label(count: int, noun: str) -> str:
    return f"{count:,} {noun}" + ("" if count == 1 else "s")


_BYTE_UNITS = ("B", "kB", "MB", "GB", "TB")
_BYTE_STEP = 1000


def format_bytes(size: int) -> str:
    value, unit = float(size), 0
    while value >= _BYTE_STEP and unit < len(_BYTE_UNITS) - 1:
        value /= _BYTE_STEP
        unit += 1
    return f"{size} B" if unit == 0 else f"{value:.1f} {_BYTE_UNITS[unit]}"


def transcript_html(transcript: Transcript) -> str:
    """Render the transcript as one HTML block; one element keeps hour-long transcripts fast."""
    colours: dict[str, int] = {}
    rows = []
    for u in transcript.utterances:
        colour = colours.setdefault(u.speaker, len(colours) % SPEAKER_COLOURS)
        rows.append(
            f'<div class="utt"><span class="ts">{format_timestamp(u.start)}</span>'
            f'<span class="spk spk-{colour}">{html.escape(u.speaker)}</span>'
            f'<span class="txt">{html.escape(u.text)}</span></div>'
        )
    return "".join(rows)
