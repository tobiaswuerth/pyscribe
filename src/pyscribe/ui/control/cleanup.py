import logging
import threading
from datetime import datetime
from functools import partial

from pyscribe.domain.jobs import JobState
from pyscribe.domain.retention import AudioRule, audio_expired
from pyscribe.ui.control.actions import SeveralRuns
from pyscribe.ui.control.outcome import REFUSALS
from pyscribe.ui.control.state import SettingsKeeper
from pyscribe.ui.control.views import RunView
from pyscribe.ui.control.worker import Worker

logger = logging.getLogger(__name__)
CHECK_EVERY_S = 3600.0


def _due_now(rule: AudioRule, view: RunView, now: datetime) -> bool:
    info, status = view.info, view.status
    return (
        info is not None
        and not info.audio_deleted
        and view.transcribed
        # A transcription that failed or was stopped may be tried again: that needs the audio.
        and (status is None or status.state is JobState.DONE)
        and audio_expired(
            rule, created=info.created, summarized=view.notes.summary is not None, now=now
        )
    )


class AudioCleanup:
    def __init__(
        self, several: SeveralRuns, settings: SettingsKeeper, *, every_s: float = CHECK_EVERY_S
    ) -> None:
        self._several = several
        self._settings = settings
        self._every_s = every_s
        self._worker = Worker("audio-cleanup")
        self._cleaning = threading.Lock()
        self._asked = False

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
        with self._worker.lock:
            self._asked = True
            self._worker.lock.notify_all()

    def start(self) -> None:
        self._worker.start(self._run)

    def stop(self) -> None:
        self._worker.stop()

    def _run(self) -> None:
        while True:
            try:
                self.clean_up()
            except REFUSALS as error:  # the save folder's drive may be back by the next look
                logger.warning("Could not look for audio to delete: %s", error)
            with self._worker.lock:
                while not self._asked and not self._worker.stopping:
                    if not self._worker.lock.wait(self._every_s):
                        break
                if self._worker.stopping:
                    return
                self._asked = False
