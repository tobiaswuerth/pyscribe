import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Literal

from pyscribe.domain.jobs import JobState
from pyscribe.domain.retention import AudioRule, audio_due, audio_expired
from pyscribe.ui.control.actions import SeveralRuns
from pyscribe.ui.control.outcome import REFUSALS
from pyscribe.ui.control.state import SettingsKeeper
from pyscribe.ui.control.views import RunView
from pyscribe.ui.control.worker import Worker

logger = logging.getLogger(__name__)
CHECK_EVERY_S = 3600.0


@dataclass(frozen=True, slots=True)
class AudioPlan:
    fate: Literal["deleted", "recording", "scheduled", "waiting", "kept"]
    rule: AudioRule
    due: datetime | None = None


def audio_plan(rule: AudioRule, view: RunView) -> AudioPlan:
    if view.info is not None and view.info.audio_deleted:
        return AudioPlan("deleted", rule)
    if view.recording is not None:
        return AudioPlan("recording", rule)
    milestones = view.milestones
    due = audio_due(rule, milestones) if milestones is not None else None
    # A transcription that failed or was stopped may be tried again: that needs the audio.
    settled = view.status is None or view.status.state is JobState.DONE
    if due is not None and view.transcribed and settled:
        return AudioPlan("scheduled", rule, due)
    if due is None and rule != "never":
        return AudioPlan("waiting", rule)
    return AudioPlan("kept", rule)


def _due_now(rule: AudioRule, view: RunView, now: datetime) -> bool:
    milestones = view.milestones
    return (
        audio_plan(rule, view).fate == "scheduled"
        and milestones is not None
        and audio_expired(rule, milestones, now=now)
    )


class AudioCleanup:
    def __init__(
        self, several: SeveralRuns, settings: SettingsKeeper, *, every_s: float = CHECK_EVERY_S
    ) -> None:
        self._several = several
        self._settings = settings
        self._worker = Worker("audio-cleanup", every_s=every_s)
        self._cleaning = threading.Lock()

    @property
    def rule(self) -> AudioRule:
        return self._settings.current.delete_audio_after

    def due(self, rule: AudioRule) -> int:
        return len(self._several.audio_due(partial(_due_now, rule)))

    def choose(self, rule: AudioRule) -> int:
        self._settings.update(delete_audio_after=rule)
        return self.clean_up()

    def clean_up(self) -> int:
        rule = self.rule
        if rule == "never":
            return 0  # spares reading every recording after each change
        with self._cleaning:
            return self._several.delete_due_audio(partial(_due_now, rule))

    def soon(self) -> None:
        self._worker.wake()

    def start(self) -> None:
        self._worker.start(self._turn)

    def stop(self) -> None:
        self._worker.stop()

    def _turn(self) -> None:
        try:
            self.clean_up()
        except REFUSALS as error:  # the save folder's drive may be back by the next look
            logger.warning("Could not look for audio to delete: %s", error)
