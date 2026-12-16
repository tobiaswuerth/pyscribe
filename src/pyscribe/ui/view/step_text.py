from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.retention import AUDIO_RULES, audio_due
from pyscribe.domain.runs import RecordingState
from pyscribe.domain.transcript import format_duration
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.stages import EXPORT, RECORD, SUMMARIZE, TRANSCRIBE, StageState
from pyscribe.ui.control.views import RunDetails, RunView
from pyscribe.ui.formatting import count_label, format_bytes, percent, remaining_text
from pyscribe.ui.view.describe import deletion_text, short_date


class Part(NamedTuple):
    icon: str
    text: str


@dataclass(frozen=True, slots=True)
class StepText:
    name: str
    detail: tuple[Part, ...]


@dataclass(frozen=True, slots=True)
class Moment:
    now: datetime
    recorded_s: float


def _plain(text: str) -> tuple[Part, ...]:
    return (Part("", text),)


def _record(view: RunView, state: StageState, moment: Moment) -> StepText:
    if state in {"recording", "paused"}:
        name = "Recording" if state == "recording" else "Paused"
        return StepText(name, _plain(format_duration(moment.recorded_s)))
    if view.info is None:
        return StepText("Record", _plain("Unreadable"))
    length = format_duration(view.info.duration_s)
    if view.info.state is RecordingState.INTERRUPTED:
        return StepText("Recorded", _plain(f"{length} \u00b7 Interrupted"))
    return StepText("Recorded", _plain(length))


def _running_detail(status: JobStatus) -> str:
    figures = [percent(status.progress)]
    if status.remaining_s is not None:
        figures.append(remaining_text(status.remaining_s).removeprefix("about "))
    return " \u00b7 ".join(figures)


def transcribing(status: JobStatus) -> tuple[str, str]:
    if status.state is JobState.QUEUED:
        return "Transcribe", "Queued"
    return "Transcribing", _running_detail(status)


def _waiting(view: RunView, settings: Settings) -> str:
    if view.recording is not None:
        automatic = settings.transcription.auto_transcribe
        return "Automatic on stop" if automatic else "After the recording"
    if view.status is not None and view.status.state is JobState.CANCELLED:
        return "Aborted"
    return "Not yet" if view.has_audio else "No audio"


def _transcribe(
    view: RunView, state: StageState, details: RunDetails | None, settings: Settings
) -> StepText:
    status = view.status
    if state == "done":
        if details is None or details.transcript is None:
            return StepText("Transcribed", ())
        counted = (
            Part("group", str(details.speakers)),
            Part("notes", count_label(details.words, "word")),
        )
        return StepText("Transcribed", counted)
    if state == "running" and status is not None:
        name, detail = transcribing(status)
        return StepText(name, _plain(detail))
    if state == "failed" and status is not None:
        return StepText("Transcribe", _plain(_failure(status)))
    return StepText("Transcribe", _plain(_waiting(view, settings)))


def _failure(status: JobStatus) -> str:
    lines = (line.strip() for line in (status.error or "").splitlines())
    return next((line for line in lines if line), "Failed")


def _summarize(view: RunView, state: StageState, settings: Settings, year: int) -> StepText:
    summary = view.notes.summary
    if summary is not None:
        return StepText("Summarized", _plain(short_date(summary.created, year=year)))
    if state == "running":
        return StepText("Summarizing", _plain("Writing the summary"))
    if state == "next":
        return StepText("Summarize", _plain("Up next"))
    if view.recording is not None and settings.auto_summarize:
        return StepText("Summarize", _plain("Automatic"))
    return StepText("Summarize", _plain("After the transcript"))


def _export(view: RunView, state: StageState) -> StepText:
    exported = view.notes.exported
    if exported is not None and state == "done":
        folder = Path(exported.folder)
        return StepText("Exported", _plain(f"Saved in {folder.name or folder}"))
    if view.transcribed and view.notes.summary is None and view.recording is None:
        return StepText("Export", _plain("Transcript only"))
    if state == "next":
        return StepText("Export", _plain("Up next"))
    return StepText(
        "Export", _plain("After the summary" if view.recording else "After the transcript")
    )


def _clean(
    view: RunView, details: RunDetails | None, settings: Settings, now: datetime
) -> StepText:
    info = view.info
    if info is not None and info.audio_deleted:
        return StepText("Audio deleted", _plain("Notes kept"))
    rule = settings.delete_audio_after
    if view.recording is not None:
        return StepText("Delete audio", _plain(AUDIO_RULES[rule]))
    settled = view.status is None or view.status.state is JobState.DONE
    milestones = view.milestones
    due = audio_due(rule, milestones) if milestones is not None else None
    if due is not None and view.transcribed and settled:
        return StepText("Delete audio", _plain(deletion_text(due, now=now)))
    if due is None and rule != "never":
        return StepText("Delete audio", _plain(AUDIO_RULES[rule]))
    size = format_bytes(details.audio_bytes) if details is not None else ""
    return StepText("Delete audio", _plain(f"{size} of audio" if size else "Kept"))


def step_texts(
    view: RunView,
    states: tuple[StageState, ...],
    details: RunDetails | None,
    settings: Settings,
    moment: Moment,
) -> tuple[StepText, ...]:
    year = moment.now.year
    return (
        _record(view, states[RECORD], moment),
        _transcribe(view, states[TRANSCRIBE], details, settings),
        _summarize(view, states[SUMMARIZE], settings, year),
        _export(view, states[EXPORT]),
        _clean(view, details, settings, moment.now),
    )
