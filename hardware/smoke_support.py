import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import numpy as np
import soundfile as sf
from fleurs import clips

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
from pyscribe.jobs.runners import Runner
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore, TranscriptionSettings
from pyscribe.summary.summarizers import Summarizers
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.services import Services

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


def put_fakes_on_path(folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    programs = {"claude": FAKE_CLAUDE, "pi": FAKE_CLI, "codex": FAKE_CLI}
    for name, script in programs.items():
        if os.name == "nt":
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


def wait_for(predicate: Callable[[], bool], deadline_s: float, what: str) -> None:
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        if predicate():
            return
        threading.Event().wait(0.2)
    fail(f"timed out waiting for {what}")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class Smoke:
    root: Path
    store: RunStore = field(init=False)
    jobs: JobManager = field(init=False)
    run_id: str = field(init=False)
    folder_lock: FolderLock = field(init=False)
    engine: EngineHost = field(init=False)

    def __post_init__(self) -> None:
        self.store = RunStore(self.root / "runs")
        self.folder_lock = FolderLock(self.store.folders.root)
        self.engine = EngineHost()
        self.jobs = JobManager(self.store, now=now)
        self.jobs.start()
        self.run_id = import_audio(self.store, self.dialog("de"), now()).id

    def controller(
        self, options: TranscriptionOptions, *, auto_transcribe: bool = True
    ) -> AppController:
        backend = default_backend()
        settings = Settings(
            save_dir=self.store.folders.root,
            transcription=TranscriptionSettings(options=options, auto_transcribe=auto_transcribe),
        )
        settings_store = SettingsStore(self.root / "flows-settings.json")
        settings_store.save(settings)
        put_fakes_on_path(self.root / "bin")
        summarizer = Summarizers()
        return AppController(
            Services(
                backend=backend,
                monitor=LevelMonitor(backend),
                recorder=Recorder(backend, RunFiles(self.store, wall_clock=now)),
                store=self.store,
                jobs=self.jobs,
                settings_store=settings_store,
                now=now,
                summarizer=summarizer,
                stop_summaries=summarizer.shutdown,
                folder_lock=self.folder_lock,
                engine=self.engine,
                hub=HuggingFace(),
            ),
            settings,
        )

    def dialog(self, language: str) -> Path:
        all_clips = clips(language)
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
    if not smoke.jobs.watch.wait_finished(run_id, JOB_DEADLINE_S):
        fail(f"transcription did not finish in {JOB_DEADLINE_S:.0f} s")
    status = smoke.jobs.watch.status(run_id)
    if status is None or status.state is not JobState.DONE:
        fail(f"transcription ended as {status}")
