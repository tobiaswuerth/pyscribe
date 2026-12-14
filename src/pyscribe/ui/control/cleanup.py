import logging
import threading
from datetime import datetime

from pyscribe.domain.retention import AudioRule, audio_expired
from pyscribe.ui.control.actions import RunActions
from pyscribe.ui.control.outcome import REFUSALS
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper
from pyscribe.ui.control.views import RunView
from pyscribe.ui.control.worker import Worker

logger = logging.getLogger(__name__)
CHECK_EVERY_S = 3600.0


def _due_now(view: RunView, rule: AudioRule, now: datetime) -> bool:
    info = view.info
    return (
        info is not None
        and not info.audio_deleted
        and view.transcribed
        and not view.busy
        and audio_expired(
            rule, created=info.created, summarized=view.notes.summary is not None, now=now
        )
    )


class AudioCleanup:
    def __init__(
        self,
        services: Services,
        reader: RunReader,
        actions: RunActions,
        settings: SettingsKeeper,
        *,
        every_s: float = CHECK_EVERY_S,
    ) -> None:
        self._s = services
        self._reader = reader
        self._actions = actions
        self._settings = settings
        self._every_s = every_s
        self._worker = Worker("audio-cleanup")
        self._cleaning = threading.Lock()
        self._asked = False

    @property
    def rule(self) -> AudioRule:
        return self._settings.current.delete_audio_after

    def due(self, rule: AudioRule) -> int:
        return len(self._due(rule))

    def choose(self, rule: AudioRule) -> int:
        self._settings.update(delete_audio_after=rule)
        return self.clean_up()

    def clean_up(self) -> int:
        with self._cleaning:
            deleted = 0
            for run_id in self._due(self.rule):
                try:
                    self._actions.delete_audio(run_id)
                except REFUSALS as error:
                    logger.warning("Kept the audio of %s: %s", run_id, error)
                else:
                    deleted += 1
            return deleted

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

    def _due(self, rule: AudioRule) -> list[str]:
        if rule == "never":
            return []  # spares reading every recording after each change
        now = self._s.now()
        return [view.id for view in self._reader.views() if _due_now(view, rule, now)]
