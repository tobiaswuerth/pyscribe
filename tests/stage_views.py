from datetime import datetime
from pathlib import Path
from typing import TypedDict, Unpack

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import Export, RunNotes, Summary
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.ui.control.views import RunView

NOW = datetime(2026, 11, 26, 9, 30).astimezone()
SUMMARY = Summary(markdown="## Summary", model="haiku", created=NOW)
EXPORT = Export(folder=str(Path("notes")), file="20261126 - Plan.md", at=NOW)


class Parts(TypedDict, total=False):
    job: JobState | None
    transcribed: bool
    summary: bool
    exported: bool
    audio_deleted: bool
    recording: RecorderState | None
    readable: bool
    status: JobStatus | None
    state: RecordingState


def stage_view(**parts: Unpack[Parts]) -> RunView:
    job = parts.get("job")
    status = parts.get("status")
    info = RunInfo(
        id="r",
        created=NOW,
        duration_s=60,
        state=parts.get("state", RecordingState.COMPLETE),
        tracks=(),
        audio_deleted=parts.get("audio_deleted", False),
    )
    if status is None and job is not None:
        status = JobStatus(state=job, stage="", progress=0.5)
    notes = RunNotes(
        summary=SUMMARY if parts.get("summary") else None,
        exports=(EXPORT,) if parts.get("exported") else (),
    )
    return RunView(
        id="r",
        info=info if parts.get("readable", True) else None,
        problem=None,
        status=status,
        recording=parts.get("recording"),
        notes=notes,
        transcribed=parts.get("transcribed", False),
    )
