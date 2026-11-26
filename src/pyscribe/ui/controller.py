"""Everything the UI can do, without any UI toolkit, so it is testable on its own."""

from collections.abc import Callable
from contextlib import ExitStack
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
from pyscribe.domain.jobs import FINISHED, JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import format_transcript
from pyscribe.domain.transcription import (
    LANGUAGES,
    PRESETS,
    ComputeDevice,
    ModelPreset,
    TranscriptionOptions,
    default_preset,
    preset,
)
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner, check_worker_url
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
        try:
            self.devices = self._s.backend.list_devices()
        finally:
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

    def recordable_devices(self) -> list[AudioDevice]:
        """Return the selected devices that are plugged in; others stay selected for later."""
        return [d for d in self.devices if d.id in self.selected]

    def start_recording(self) -> str:
        devices = self.recordable_devices()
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
        folder = path.expanduser().resolve()
        if not folder.is_dir():
            msg = f"{folder} is not an existing folder. Create it first or choose another one."
            raise ValueError(msg)
        # Saved first, so a failed write leaves recordings going where the UI says they go.
        self._save(self.settings.model_copy(update={"save_dir": folder}))
        self._s.store.root = folder
        self._s.jobs.load_existing()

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

    def set_language(self, language: str) -> None:
        """Switch language; a model that does not speak it is replaced by the language's default."""
        options: dict[str, object] = {"language": language}
        if (
            language in LANGUAGES
            and language not in preset(self.transcription.options.model).languages
        ):
            options["model"] = default_preset(language)
        self._update(options=options)

    def models(self) -> list[ModelPreset]:
        """List the models that transcribe the chosen language."""
        language = self.transcription.options.language
        return [p for p in PRESETS if language in p.languages]

    def set_diarize(self, *, enabled: bool) -> None:
        self._update(options={"diarize": enabled})

    def set_auto_transcribe(self, *, enabled: bool) -> None:
        self._update(settings={"auto_transcribe": enabled})

    def set_remote(self, url: str, token: str) -> None:
        url = url.strip()
        if url:
            check_worker_url(url)
        self._update(settings={"remote_url": url, "remote_token": token.strip()})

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

    def transcribe(self, run_id: str, model: str | None = None) -> None:
        """Queue a run with the saved options, or with another model for just this run."""
        if self._s.store.load_info(run_id).audio_deleted:
            msg = "The audio of this recording was deleted, so it cannot be transcribed again."
            raise InvalidTransitionError(msg)
        options = self.transcription.options
        if model is not None:
            options = TranscriptionOptions.model_validate(options.model_dump() | {"model": model})
        self._s.jobs.enqueue(run_id, options, self.runner())

    def abort(self, run_id: str) -> None:
        self._s.jobs.cancel(run_id)

    def transcript_text(self, run_id: str) -> str | None:
        transcript = self._s.store.load_transcript(run_id)
        return None if transcript is None else format_transcript(transcript)

    def run_dir(self, run_id: str) -> Path:
        return self._s.store.run_dir(run_id)

    def delete_audio(self, run_id: str) -> None:
        """Free the space of a transcribed recording; its transcript stays."""
        self._ensure_idle(run_id)
        if self._s.store.load_transcript(run_id) is None:
            msg = "Delete the audio only after the recording was transcribed."
            raise InvalidTransitionError(msg)
        self._s.store.delete_audio(run_id)

    def delete_run(self, run_id: str) -> None:
        """Delete a recording with its audio, transcript and status."""
        self._ensure_idle(run_id)
        self._s.store.delete_run(run_id)
        self._s.jobs.forget(run_id)

    def _ensure_idle(self, run_id: str) -> None:
        if self._s.recorder.status().run_id == run_id:
            msg = "Stop the recording first."
            raise InvalidTransitionError(msg)
        status = self._s.jobs.status(run_id)
        if status is not None and status.state not in FINISHED:
            msg = "Abort the transcription of this recording first."
            raise InvalidTransitionError(msg)

    def import_file(self, source: Path) -> RunInfo:
        info = import_audio(self._s.store, source, self._s.now())
        if self.transcription.auto_transcribe:
            self.transcribe(info.id)
        return info

    def shutdown(self) -> None:
        """Save the recording, then release devices and stop jobs, whatever fails on the way."""
        with ExitStack() as cleanup:
            cleanup.callback(self._s.jobs.shutdown)
            cleanup.callback(self._s.monitor.close)
            if self._s.recorder.status().state is not RecorderState.IDLE:
                self._s.recorder.stop()

    def _save(self, settings: Settings) -> None:
        self._s.settings_store.save(settings)
        self.settings = settings
