from contextlib import ExitStack
from datetime import datetime
from typing import Final

from pyscribe.domain.devices import RecorderState
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.actions import RunActions, SeveralRuns
from pyscribe.ui.control.audio_export import AudioExport
from pyscribe.ui.control.automation import Automation
from pyscribe.ui.control.cleanup import AudioCleanup
from pyscribe.ui.control.cuts import Cuts
from pyscribe.ui.control.devices import Devices
from pyscribe.ui.control.layout import Layout
from pyscribe.ui.control.notes import NoteFiles
from pyscribe.ui.control.permission import MicrophoneAccess
from pyscribe.ui.control.playback import Playback
from pyscribe.ui.control.recording import Recording
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SaveFolder, SettingsKeeper, WorkGuard
from pyscribe.ui.control.summaries import Summaries
from pyscribe.ui.control.transcription import SpeakerSetup, TranscriptionChoices
from pyscribe.ui.control.updates import Updates
from pyscribe.ui.control.window import WindowKeeper


class AppController:
    def __init__(self, services: Services, settings: Settings) -> None:
        self._s: Final = services
        self._settings: Final = SettingsKeeper(services.settings_store, settings)
        self.guard: Final = WorkGuard(services)
        self.folder: Final = SaveFolder(services, self._settings, self.guard)
        self.devices: Final = Devices(services, self._settings)
        self.transcription: Final = TranscriptionChoices(
            self._settings, apple_silicon=services.apple_silicon
        )
        self.speakers: Final = SpeakerSetup(services.hub, self._settings)
        self.runs: Final = RunReader(services)
        self.search: Final = services.search(services.store)
        self.actions: Final = RunActions(
            services, self.runs, self.guard, self._settings, self.speakers
        )
        self.several: Final = SeveralRuns(services, self.runs, self.guard, self.actions)
        self.recording: Final = Recording(
            services.recorder, self.devices, self.guard, self.actions.queued
        )
        self.summaries: Final = Summaries(services, self.runs, self.guard, self._settings)
        self.automatic: Final = Automation(
            services.jobs, self.summaries, self.runs, self._settings, self.guard
        )
        self.notes: Final = NoteFiles(services, self.runs, self._settings, self.guard)
        self.cleanup: Final = AudioCleanup(self.several, self._settings)
        self.microphones: Final = MicrophoneAccess(services.microphones)
        self.playback: Final = Playback(lambda: services.store)
        self.cuts: Final = Cuts(services, self.runs, self.guard)
        self.audio_export: Final = AudioExport(services, self.runs)
        self.updates: Final = Updates(services, self._settings)
        self.layout: Final = Layout(self._settings)
        self.window: Final = WindowKeeper(self._settings)
        self.guard.when_changed(self.cleanup.soon)
        services.jobs.when_transcribed(lambda _run_id: self.cleanup.soon())
        self.actions.when_saved(self.playback.soon)

    @property
    def settings(self) -> Settings:
        return self._settings.current

    def now(self) -> datetime:
        return self._s.now()

    def shutdown(self) -> None:
        # Whatever fails on the way, the rest still happens.
        try:
            self._s.stop_summaries()
        finally:
            with ExitStack() as cleanup:  # its callbacks run last first
                cleanup.callback(self._s.folder_lock.close)
                cleanup.callback(self._s.engine.close)
                cleanup.callback(self._s.jobs.shutdown)
                cleanup.callback(self.automatic.stop)
                cleanup.callback(self.cleanup.stop)
                cleanup.callback(self.playback.stop)
                cleanup.callback(self._s.monitor.close)
                cleanup.callback(self.window.keep)
                if self._s.recorder.status().state is not RecorderState.IDLE:
                    self.recording.stop()  # the status tells the next start
