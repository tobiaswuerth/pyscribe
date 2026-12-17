from typing import Literal

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState
from pyscribe.ui.control.views import RunView

StageState = Literal["done", "next", "ready", "running", "failed", "pending", "recording", "paused"]
RECORD, TRANSCRIBE, SUMMARIZE, EXPORT, DELETE_AUDIO = range(5)
STEP_NAMES = ("record", "transcribe", "summarize", "export", "delete-audio")


def _recorded(view: RunView) -> StageState:
    if view.info is None:
        return "failed"
    if view.recording is RecorderState.RECORDING:
        return "recording"
    return "paused" if view.recording is RecorderState.PAUSED else "done"


def _transcribed(view: RunView) -> StageState:
    state = view.status.state if view.status is not None else None
    if state in {JobState.QUEUED, JobState.RUNNING}:
        return "running"
    if state is JobState.FAILED:
        return "failed"
    return "done" if view.transcribed else "pending"


def _exported(view: RunView) -> StageState:
    exported = view.notes.exported
    if exported is None:
        return "pending"
    summary, status = view.notes.summary, view.status
    changed = [
        summary.created if summary is not None else None,
        status.finished_at if status is not None and status.state is JobState.DONE else None,
    ]
    return "pending" if any(at is not None and at > exported.at for at in changed) else "done"


def _summarized(view: RunView, *, summarizing: bool) -> StageState:
    if summarizing:
        return "running"
    return "done" if view.notes.summary is not None else "pending"


def _doable(view: RunView) -> tuple[tuple[int, bool], ...]:
    transcribing = view.busy
    return (
        (TRANSCRIBE, view.has_audio),
        (SUMMARIZE, view.transcribed and not transcribing),
        (EXPORT, view.transcribed or view.notes.summary is not None),
        (DELETE_AUDIO, view.transcribed and not transcribing),
    )


def stage_states(view: RunView, *, summarizing: bool) -> tuple[StageState, ...]:
    states: list[StageState] = [
        _recorded(view),
        _transcribed(view),
        _summarized(view, summarizing=summarizing),
        _exported(view),
        "done" if view.info is not None and view.info.audio_deleted else "pending",
    ]
    if view.info is None or view.recording is not None:
        return tuple(states)
    for step, able in _doable(view):
        if able and states[step] == "pending":
            states[step] = "ready" if "next" in states else "next"
    return tuple(states)
