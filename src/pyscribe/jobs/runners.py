"""Where a job runs: in a local engine process, or on a remote worker over HTTP."""

from pathlib import Path
from typing import Protocol

from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import RUNTIME_TARGET, EngineEvent, EngineRequest
from pyscribe.engine.process import EngineJob


class RunningJob(Protocol):
    @property
    def finished(self) -> bool: ...

    def poll(self, timeout: float) -> EngineEvent | None: ...

    def cancel(self) -> None: ...


class Runner(Protocol):
    @property
    def name(self) -> str: ...

    def start(self, run_dir: Path, info: RunInfo, options: TranscriptionOptions) -> RunningJob: ...


class LocalRunner:
    def __init__(self, target: str = RUNTIME_TARGET) -> None:
        self._target = target

    @property
    def name(self) -> str:
        return "local"

    def start(self, run_dir: Path, info: RunInfo, options: TranscriptionOptions) -> EngineJob:
        tracks = tuple(str(run_dir / t.file) for t in info.tracks)
        return EngineJob(EngineRequest(tracks=tracks, options=options), self._target)
