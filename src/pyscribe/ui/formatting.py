import html
import math
from datetime import datetime

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import STARTING, JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcript import Transcript, format_timestamp
from pyscribe.ui.theme import SPEAKER_COLOURS


def format_created(created: datetime) -> str:
    return created.astimezone().strftime("%d %b %Y, %H:%M")


_HOUR_S = 3600
_MINUTE_S = 60


def remaining_text(seconds: float) -> str:
    if seconds < _MINUTE_S:
        return "less than a minute left"
    hours, minutes = divmod(math.floor(seconds / _MINUTE_S + 0.5), 60)
    if not hours:
        return f"about {minutes} min left"
    return f"about {hours} h {minutes} min left" if minutes else f"about {hours} h left"


def _stage_parts(status: JobStatus) -> list[str]:
    fraction = status.progress if status.stage_progress is None else status.stage_progress
    percent = [f"{round(fraction * 100)} %"] if fraction > 0 else []
    return [status.stage or STARTING, *percent]


def running_text(status: JobStatus) -> str:
    return " ".join(_stage_parts(status))


def stage_text(status: JobStatus) -> str:
    left = [] if status.remaining_s is None else [remaining_text(status.remaining_s)]
    return " \u00b7 ".join([*_stage_parts(status), *left])


_JOB_KINDS = {
    JobState.QUEUED: "queued",
    JobState.RUNNING: "transcribing",
    JobState.DONE: "transcribed",
    JobState.FAILED: "failed",
    JobState.CANCELLED: "aborted",
}


def status_kind(
    info: RunInfo | None, status: JobStatus | None, *, recording: RecorderState | None
) -> str:
    if recording is not None:
        return "paused" if recording is RecorderState.PAUSED else "recording"
    if info is None:
        return "unreadable"
    if status is None:
        return "interrupted" if info.state is RecordingState.INTERRUPTED else "recorded"
    return _JOB_KINDS[status.state]


def status_text(
    info: RunInfo | None, status: JobStatus | None, *, recording: RecorderState | None
) -> str:
    if status is not None and status.state is JobState.RUNNING and recording is None and info:
        return running_text(status)
    return status_kind(info, status, recording=recording).capitalize()


def count_label(count: int, noun: str) -> str:
    return f"{count:,} {noun}" + ("" if count == 1 else "s")


_BYTE_UNITS = ("B", "kB", "MB", "GB", "TB")
_BYTE_STEP = 1000


def format_bytes(size: int) -> str:
    value, unit = float(size), 0
    while round(value, 1) >= _BYTE_STEP and unit < len(_BYTE_UNITS) - 1:
        value /= _BYTE_STEP
        unit += 1
    return f"{size} B" if unit == 0 else f"{value:.1f} {_BYTE_UNITS[unit]}"


def transcript_html(transcript: Transcript) -> str:
    # One element keeps hour-long transcripts fast.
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
