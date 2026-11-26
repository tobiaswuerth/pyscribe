"""Everything the UI can do, without any UI toolkit, so it is testable on its own."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pyscribe.audio.backend import AudioBackend
from pyscribe.audio.importer import import_audio
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder, RecorderStatus
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import format_transcript
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore, TranscriptionSettings

RunOn = Literal["gpu", "cpu", "remote"]


@dataclass(frozen=True, slots=True)
class Services:
    backend: AudioBackend
    monitor: LevelMonitor
    recorder: Recorder
    store: RunStore
    jobs: JobManager
    settings_store: SettingsStore
    now: Callable[[], datetime]
    local_runner: Callable[[], Runner] = LocalRunner


@dataclass(frozen=True, slots=True)
class RunView:
    id: str
    info: RunInfo | None
    problem: str | None
    status: JobStatus | None
    recording: bool


class AppController:
    def __init__(self, services: Services) -> None:
        self._s = services
        self.settings = services.settings_store.load()
        services.store.root = self.settings.save_dir
        self.devices: list[AudioDevice] = []
        self.selected: set[str] = set(self.settings.selected_devices)

    # Devices -----------------------------------------------------------------------------------

    def refresh_devices(self) -> None:
        # The audio API only sees newly plugged devices once every stream is closed.
        self._s.monitor.close()
        self.devices = self._s.backend.list_devices()
        self._s.monitor.watch(self.devices)

    def levels(self) -> dict[str, float]:
        """Live meter level 0..1 of every device, recording or not."""
        return self._s.monitor.levels()

    def device_problems(self) -> dict[str, str]:
        return self._s.monitor.problems()

    def devices_of(self, kind: DeviceKind) -> list[AudioDevice]:
        return [d for d in self.devices if d.kind is kind]

    def toggle_device(self, device_id: str) -> None:
        device = next((d for d in self.devices if d.id == device_id), None)
        if device is None:
            msg = "That device is no longer available. Refresh the device list."
            raise ValueError(msg)
        recording = self._s.recorder.status().state is not RecorderState.IDLE
        if device_id in self.selected:
            if recording:
                self._s.recorder.remove_device(device_id)
            self.selected.discard(device_id)
        else:
            if recording:
                self._s.recorder.add_device(device)
            self.selected.add(device_id)
        self._save(
            self.settings.model_copy(update={"selected_devices": tuple(sorted(self.selected))})
        )

    # Recording ---------------------------------------------------------------------------------

    def recorder_status(self) -> RecorderStatus:
        return self._s.recorder.status()

    def start_recording(self) -> str:
        devices = [d for d in self.devices if d.id in self.selected]
        if not devices:
            msg = "Select at least one microphone or speaker to record."
            raise ValueError(msg)
        return self._s.recorder.start(devices)

    def pause_or_resume(self) -> None:
        if self._s.recorder.status().state is RecorderState.PAUSED:
            self._s.recorder.resume()
        else:
            self._s.recorder.pause()

    def stop_recording(self) -> RunInfo:
        info = self._s.recorder.stop()
        if self.settings.transcription.auto_transcribe:
            self.transcribe(info.id)
        return info

    @property
    def save_dir(self) -> Path:
        return self.settings.save_dir

    def set_save_dir(self, path: Path) -> None:
        if self._s.recorder.status().state is not RecorderState.IDLE:
            msg = "Stop the recording before changing the folder."
            raise InvalidTransitionError(msg)
        if self._s.jobs.busy:
            msg = "Wait for transcriptions to finish (or abort them) before changing the folder."
            raise InvalidTransitionError(msg)
        self._s.store.root = path
        self._s.jobs.load_existing()
        self._save(self.settings.model_copy(update={"save_dir": path}))

    # Transcription settings --------------------------------------------------------------------

    @property
    def transcription(self) -> TranscriptionSettings:
        return self.settings.transcription

    @property
    def run_on(self) -> RunOn:
        if self.transcription.backend == "remote":
            return "remote"
        return "gpu" if self.transcription.options.device is ComputeDevice.CUDA else "cpu"

    def set_run_on(self, run_on: RunOn) -> None:
        if run_on == "remote":
            self._update(settings={"backend": "remote"})
            return
        device = ComputeDevice.CPU if run_on == "cpu" else ComputeDevice.CUDA
        self._update(settings={"backend": "local"}, options={"device": device})

    def set_model(self, model: str) -> None:
        self._update(options={"model": model})

    def set_diarize(self, *, enabled: bool) -> None:
        self._update(options={"diarize": enabled})

    def set_max_speakers(self, value: int | None) -> None:
        self._update(options={"max_speakers": value})

    def set_auto_transcribe(self, *, enabled: bool) -> None:
        self._update(settings={"auto_transcribe": enabled})

    def set_remote(self, url: str, token: str) -> None:
        self._update(settings={"remote_url": url.strip(), "remote_token": token.strip()})

    def _update(
        self, *, settings: dict[str, object] | None = None, options: dict[str, object] | None = None
    ) -> None:
        current = self.transcription
        new_options = TranscriptionOptions.model_validate(
            current.options.model_dump() | (options or {})
        )
        transcription = TranscriptionSettings.model_validate(
            current.model_dump() | (settings or {}) | {"options": new_options}
        )
        self._save(self.settings.model_copy(update={"transcription": transcription}))

    def runner(self) -> Runner:
        if self.transcription.backend == "remote":
            return RemoteRunner(self.transcription.remote_url, self.transcription.remote_token)
        return self._s.local_runner()

    # Runs --------------------------------------------------------------------------------------

    def runs(self) -> list[RunView]:
        statuses = self._s.jobs.statuses()
        recording = self._s.recorder.status().run_id
        return [
            RunView(e.id, e.info, e.problem, statuses.get(e.id), e.id == recording)
            for e in self._s.store.list_runs()
        ]

    def job_statuses(self) -> dict[str, JobStatus]:
        return self._s.jobs.statuses()

    def transcribe(self, run_id: str) -> None:
        self._s.jobs.enqueue(run_id, self.transcription.options, self.runner())

    def abort(self, run_id: str) -> None:
        self._s.jobs.cancel(run_id)

    def transcript_text(self, run_id: str) -> str | None:
        transcript = self._s.store.load_transcript(run_id)
        return None if transcript is None else format_transcript(transcript)

    def run_dir(self, run_id: str) -> Path:
        return self._s.store.run_dir(run_id)

    def import_file(self, source: Path) -> RunInfo:
        info = import_audio(self._s.store, source, self._s.now())
        if self.transcription.auto_transcribe:
            self.transcribe(info.id)
        return info

    def shutdown(self) -> None:
        self._s.monitor.close()
        if self._s.recorder.status().state is not RecorderState.IDLE:
            self._s.recorder.stop()
        self._s.jobs.shutdown()

    def _save(self, settings: Settings) -> None:
        self._s.settings_store.save(settings)
        self.settings = settings
