from typing import Literal

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState
from pyscribe.ui.control.views import RunView

StageState = Literal["done", "next", "running", "failed", "pending", "recording", "paused"]
_BUSY = frozenset({"running", "failed", "recording", "paused"})
_CAN_BE_NEXT = (1, 2, 3)
"""Transcribe, summarize and export; the audio is deleted by a rule or on request, never next."""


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
        status.finished_at if status is not None else None,
    ]
    return "pending" if any(at is not None and at > exported.at for at in changed) else "done"


def stage_states(view: RunView, *, summarizing: bool) -> tuple[StageState, ...]:
    summarized: StageState = (
        "done" if view.notes.summary is not None else "running" if summarizing else "pending"
    )
    states: list[StageState] = [
        _recorded(view),
        _transcribed(view),
        summarized,
        _exported(view),
        "done" if view.info is not None and view.info.audio_deleted else "pending",
    ]
    if not _BUSY & set(states):
        first = next((i for i in _CAN_BE_NEXT if states[i] == "pending"), None)
        if first is not None:
            states[first] = "next"
    return tuple(states)
