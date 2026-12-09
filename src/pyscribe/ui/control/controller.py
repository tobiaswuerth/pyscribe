"""The window's controller: every part of what the window can do, composed on the services."""

from contextlib import ExitStack

from pyscribe.domain.devices import RecorderState
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.actions import RunActions, SeveralRuns
from pyscribe.ui.control.devices import Devices
from pyscribe.ui.control.notes import NoteFiles
from pyscribe.ui.control.recording import Recording
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.search import RunSearch
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SaveFolder, SettingsKeeper, WorkGuard
from pyscribe.ui.control.summaries import Summaries
from pyscribe.ui.control.transcription import SpeakerSetup, TranscriptionChoices


class AppController:
    """Serves every window of one PyScribe; each part does one kind of thing."""

    def __init__(self, services: Services, settings: Settings) -> None:
        """Serve the windows with the loaded settings; the store already uses their folder."""
        self._s = services
        self._settings = SettingsKeeper(services.settings_store, settings)
        self.guard = WorkGuard(services)
        self.folder = SaveFolder(services, self._settings, self.guard)
        self.devices = Devices(services, self._settings)
        self.transcription = TranscriptionChoices(self._settings)
        self.speakers = SpeakerSetup(services.hub, self._settings)
        self.runs = RunReader(services)
        self.search = RunSearch(services.store)
        self.actions = RunActions(services, self.runs, self.guard, self._settings, self.speakers)
        self.several = SeveralRuns(services, self.runs, self.guard, self.actions)
        self.recording = Recording(services.recorder, self.devices, self.guard, self.actions.queued)
        self.summaries = Summaries(services, self.runs, self.guard, self._settings)
        self.notes = NoteFiles(services, self.runs, self._settings)

    @property
    def settings(self) -> Settings:
        return self._settings.current

    def shutdown(self) -> None:
        """End a running summary, save the recording, release devices, stop jobs, free the folder.

        Whatever fails on the way, the rest still happens.
        """
        try:
            self._s.stop_summaries()
        finally:
            with ExitStack() as cleanup:
                cleanup.callback(self._s.folder_lock.close)
                cleanup.callback(self._s.jobs.shutdown)
                cleanup.callback(self._s.monitor.close)
                if self._s.recorder.status().state is not RecorderState.IDLE:
                    self.recording.stop()  # the status tells the next start
