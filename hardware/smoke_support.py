import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import NoReturn, Protocol

import fleurs
import httpx2
import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI

from pyscribe.audio.backend import AudioBackend, Clock
from pyscribe.audio.importer import import_audio
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.platform import default_backend
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.engine.audio_io import SAMPLE_RATE, decode_mono_16k
from pyscribe.engine.hub import HuggingFace
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore, TranscriptionSettings
from pyscribe.summary.summarizers import Summarizers
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.services import LocalRunners, Services

JOB_DEADLINE_S = 900.0
EXPECTED_SPEAKERS = 2
RECORDED_S = 3.0  # 1.5 s before the pause plus 1.5 s after it
DURATION_TOLERANCE_S = 0.4
ALIGNMENT_TOLERANCE_S = 0.05
GPU = TranscriptionOptions(model="german-turbo", device=ComputeDevice.CUDA)
CPU = TranscriptionOptions(model="parakeet-cpu", device=ComputeDevice.CPU)
ENGLISH = (
    TranscriptionOptions(model="english-distil", device=ComputeDevice.CUDA, language="en"),
    TranscriptionOptions(model="english-parakeet", device=ComputeDevice.CPU, language="en"),
)
RECOGNISED_SHARE = 0.6
FAKE_CLAUDE = Path(__file__).resolve().parents[1] / "tests" / "fake_claude.py"
FAKE_CLI = FAKE_CLAUDE.with_name("fake_cli.py")
"""Stands in for Codex, Pi and OpenClaw, which the smoke test must not pay for."""


def now() -> datetime:
    return datetime.now().astimezone()


def put_fakes_on_path(folder: Path, *, windows: bool = os.name == "nt") -> None:
    folder.mkdir(exist_ok=True)
    programs = {"claude": FAKE_CLAUDE, "pi": FAKE_CLI, "codex": FAKE_CLI}
    for name, script in programs.items():
        if windows:
            shim = folder / f"{name}.cmd"
            shim.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            shim = folder / name
            shim.write_text(
                f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
            )
            shim.chmod(0o755)
    os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


def fail(message: str) -> NoReturn:
    raise AssertionError(message)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class App(Protocol):
    @property
    def returncode(self) -> int | None: ...

    def communicate(self, *, timeout: float) -> tuple[str, str]: ...

    def terminate(self) -> None: ...


class WorkerServer(Protocol):
    should_exit: bool

    @property
    def started(self) -> bool: ...

    def run(self) -> None: ...


def launch_app(argv: list[str]) -> subprocess.Popen[str]:
    # A real process: NiceGUI's ui.run deliberately does nothing inside multiprocessing children.
    return subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "pyscribe", *argv], stderr=subprocess.PIPE, text=True
    )


def uvicorn_server(app: FastAPI, port: int) -> uvicorn.Server:
    return uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))


_GET = partial(httpx2.get, timeout=2)


def job_manager(store: RunStore) -> JobManager:
    return JobManager(store, now=now)


@dataclass(frozen=True)
class Outside:
    clips: Callable[[str], list[fleurs.Clip]] = fleurs.clips
    backend: Callable[[], AudioBackend] = default_backend
    recorder: Callable[[AudioBackend, RunFiles], Recorder] = Recorder
    audio_clock: Clock | None = None
    store: Callable[[Path], RunStore] = RunStore
    jobs: Callable[[RunStore], JobManager] = job_manager
    hub: Callable[[], HuggingFace] = HuggingFace
    controller: Callable[[Services, Settings], AppController] = AppController
    local_runner: LocalRunners = LocalRunner
    remote_runner: Callable[[str, str], Runner] = RemoteRunner
    server: Callable[[FastAPI, int], WorkerServer] = uvicorn_server
    port: Callable[[], int] = free_port
    launch: Callable[[list[str]], App] = launch_app
    get: Callable[[str], httpx2.Response] = _GET
    clock: Callable[[], float] = time.monotonic
    wait: Callable[[float], None] = time.sleep
    job_deadline_s: float = JOB_DEADLINE_S
    abort_deadline_s: float = 20.0


REAL = Outside()


@dataclass
class Smoke:
    root: Path
    outside: Outside = REAL
    store: RunStore = field(init=False)
    jobs: JobManager = field(init=False)
    run_id: str = field(init=False)
    folder_lock: FolderLock = field(init=False)
    engine: EngineHost = field(init=False)

    def __post_init__(self) -> None:
        self.store = self.outside.store(self.root / "runs")
        self.folder_lock = FolderLock(self.store.folders.root)
        self.engine = EngineHost()
        self.jobs = self.outside.jobs(self.store)
        self.jobs.start()
        self.run_id = import_audio(self.store, self.dialog("de"), now()).id

    def controller(
        self, options: TranscriptionOptions, *, auto_transcribe: bool = True
    ) -> AppController:
        backend = self.outside.backend()
        settings = Settings(
            save_dir=self.store.folders.root,
            transcription=TranscriptionSettings(options=options, auto_transcribe=auto_transcribe),
        )
        settings_store = SettingsStore(self.root / "flows-settings.json")
        settings_store.save(settings)
        put_fakes_on_path(self.root / "bin")
        summarizer = Summarizers()
        return self.outside.controller(
            Services(
                backend=backend,
                monitor=LevelMonitor(backend, clock=self.outside.audio_clock),
                recorder=self.recorder(backend),
                store=self.store,
                jobs=self.jobs,
                settings_store=settings_store,
                now=now,
                summarizer=summarizer,
                stop_summaries=summarizer.shutdown,
                folder_lock=self.folder_lock,
                engine=self.engine,
                hub=self.outside.hub(),
                local_runner=self.outside.local_runner,
                clock=self.outside.clock,
            ),
            settings,
        )

    def recorder(self, backend: AudioBackend) -> Recorder:
        files = RunFiles(self.store, wall_clock=now, clock=self.outside.audio_clock)
        return self.outside.recorder(backend, files)

    def wait_for(self, predicate: Callable[[], bool], deadline_s: float, what: str) -> None:
        end = self.outside.clock() + deadline_s
        while self.outside.clock() < end:
            if predicate():
                return
            self.outside.wait(0.2)
        fail(f"timed out waiting for {what}")

    def dialog(self, language: str) -> Path:
        all_clips = self.outside.clips(language)
        first, second = decode_mono_16k(all_clips[0].path), decode_mono_16k(all_clips[2].path)
        gap = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        target = self.root / f"dialog-{language}.flac"
        sf.write(target, np.concatenate([first, gap, second, gap, first, gap, second]), SAMPLE_RATE)
        return target

    def transcribe(
        self, options: TranscriptionOptions, runner: Runner, run_id: str | None = None
    ) -> set[str]:
        run_id = run_id or self.run_id
        self.jobs.enqueue(run_id, options, runner)
        wait_done(self, run_id)
        transcript = self.store.load_transcript(run_id)
        if transcript is None or not transcript.utterances:
            fail("no transcript written")
        return {u.speaker for u in transcript.utterances}


def wait_done(smoke: Smoke, run_id: str) -> None:
    deadline_s = smoke.outside.job_deadline_s
    if not smoke.jobs.watch.wait_finished(run_id, deadline_s):
        fail(f"transcription did not finish in {deadline_s:.0f} s")
    status = smoke.jobs.watch.status(run_id)
    if status is None or status.state is not JobState.DONE:
        fail(f"transcription ended as {status}")
