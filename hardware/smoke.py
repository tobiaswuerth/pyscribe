"""End-to-end smoke test with real devices, models and HTTP, and the app's user flows.

The `flows`, `several` and `recorded` steps drive the app's controller as the window does: import
a file or record, transcribe, rename, summarize (with tests/fake_claude.py in place of Claude),
check the counts the list shows, save the note into a notes folder, archive, delete the audio and
the entry, and do the same to two recordings at once. Not covered here: Hugging Face connect (it
needs the owner's token), window mode and the page itself (tests/test_ui*.py drive those).

    uv run nox -s smoke                    # needs a CUDA GPU and audio devices
    uv run nox -s smoke -- --skip gpu cpu  # skip steps by name (see STEPS)

Recordings go to a temporary folder that is deleted afterwards. The first run downloads the
models and the German and English FLEURS clips (about 9 GB in total).
"""

import argparse
import logging
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import NoReturn

import httpx2
import numpy as np
import soundfile as sf
import uvicorn
from fleurs import clips, normalise

from pyscribe.audio.importer import import_audio
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.platform import default_backend
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.engine.audio_io import SAMPLE_RATE, decode_mono_16k
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore, TranscriptionSettings
from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.ui.controller import AppController, Services
from pyscribe.worker.server import create_app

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
logger = logging.getLogger("smoke")


def now() -> datetime:
    return datetime.now().astimezone()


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

    def __post_init__(self) -> None:
        self.store = RunStore(self.root / "runs")
        self.folder_lock = FolderLock(self.store.root)
        self.jobs = JobManager(self.store, now=now)
        self.jobs.start()
        self.run_id = import_audio(self.store, self.dialog("de"), now()).id

    def controller(
        self, options: TranscriptionOptions, *, auto_transcribe: bool = True
    ) -> AppController:
        """Build the app's controller over this smoke test's store, as the window does."""
        backend = default_backend()
        settings = Settings(
            save_dir=self.store.root,
            transcription=TranscriptionSettings(options=options, auto_transcribe=auto_transcribe),
        )
        settings_store = SettingsStore(self.root / "flows-settings.json")
        settings_store.save(settings)
        summarizer = ClaudeCli([sys.executable, str(FAKE_CLAUDE)])
        return AppController(
            Services(
                backend=backend,
                monitor=LevelMonitor(backend),
                recorder=Recorder(backend, self.store, wall_clock=now),
                store=self.store,
                jobs=self.jobs,
                settings_store=settings_store,
                now=now,
                summarizer=summarizer,
                stop_summaries=summarizer.shutdown,
                folder_lock=self.folder_lock,
            ),
            settings,
        )

    def dialog(self, language: str) -> Path:
        """Two different FLEURS readers, alternating, as one two-speaker recording."""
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
        if not self.jobs.wait_finished(run_id, JOB_DEADLINE_S):
            fail(f"transcription did not finish in {JOB_DEADLINE_S:.0f} s")
        status = self.jobs.status(run_id)
        if status is None or status.state is not JobState.DONE:
            fail(f"transcription ended as {status}")
        transcript = self.store.load_transcript(run_id)
        if transcript is None or not transcript.utterances:
            fail("no transcript written")
        return {u.speaker for u in transcript.utterances}


def step_devices(smoke: Smoke) -> None:
    devices = default_backend().list_devices()
    inputs = [d.name for d in devices if d.kind is DeviceKind.INPUT]
    outputs = [d.name for d in devices if d.kind is DeviceKind.OUTPUT]
    print(f"      microphones: {inputs or 'none connected'}; speakers: {outputs}")
    if not outputs:
        fail("no speaker found; Windows lists no audio output device")
    del smoke


def step_recording(smoke: Smoke) -> None:
    """Record one microphone (if any is connected) and one speaker together."""
    backend = default_backend()
    devices = backend.list_devices()
    chosen = [
        d
        for kind in (DeviceKind.INPUT, DeviceKind.OUTPUT)
        for d in [next((d for d in devices if d.kind is kind), None)]
        if d is not None
    ]
    if not chosen:
        fail("no audio device to record")
    recorder = Recorder(backend, smoke.store, wall_clock=now)
    recorder.start(chosen)
    threading.Event().wait(1.5)
    recorder.pause()
    threading.Event().wait(1.0)
    recorder.resume()
    threading.Event().wait(1.5)
    info = recorder.stop()
    run_dir = smoke.store.run_dir(info.id)
    lengths = [len(decode_mono_16k(run_dir / t.file)) / SAMPLE_RATE for t in info.tracks]
    if abs(info.duration_s - RECORDED_S) > DURATION_TOLERANCE_S:
        fail(f"duration {info.duration_s:.2f} s, expected about {RECORDED_S} s")
    if max(lengths) - min(lengths) > ALIGNMENT_TOLERANCE_S:
        fail(f"tracks differ in length: {lengths}")


def step_gpu(smoke: Smoke) -> None:
    found = smoke.transcribe(GPU, LocalRunner())
    if len(found) < EXPECTED_SPEAKERS:
        fail(f"expected two speakers, got {found}")
    transcript = smoke.store.load_transcript(smoke.run_id)
    if transcript is None or "Wissenschaft" not in " ".join(u.text for u in transcript.utterances):
        fail("expected the German sentence about 'Wissenschaft'")


def step_abort(smoke: Smoke) -> None:
    smoke.jobs.enqueue(smoke.run_id, GPU, LocalRunner())

    def running() -> bool:
        status = smoke.jobs.status(smoke.run_id)
        return status is not None and status.state is JobState.RUNNING

    wait_for(running, 60, "the job to start")
    smoke.jobs.cancel(smoke.run_id)
    if not smoke.jobs.wait_finished(smoke.run_id, 20):
        fail("abort took longer than 20 s")
    status = smoke.jobs.status(smoke.run_id)
    if status is None or status.state is not JobState.CANCELLED:
        fail(f"aborted job ended as {status}")


def step_cpu(smoke: Smoke) -> None:
    smoke.transcribe(CPU, LocalRunner())


def step_english(smoke: Smoke) -> None:
    run_id = import_audio(smoke.store, smoke.dialog("en"), now()).id
    expected = set(normalise(clips("en")[0].text).split())
    for options in ENGLISH:
        found = smoke.transcribe(options, LocalRunner(), run_id)
        if len(found) < EXPECTED_SPEAKERS:
            fail(f"{options.model}: expected two speakers, got {found}")
        transcript = smoke.store.load_transcript(run_id)
        heard = (
            set(normalise(" ".join(u.text for u in transcript.utterances)).split())
            if transcript
            else set()
        )
        if len(expected & heard) < RECOGNISED_SHARE * len(expected):
            fail(f"{options.model} recognised too little of the English sentence")


def step_remote(smoke: Smoke) -> None:
    worker_store = RunStore(smoke.root / "worker")
    worker_jobs = JobManager(worker_store, now=now)
    worker_jobs.start()
    token, port = secrets.token_urlsafe(16), free_port()
    app = create_app(worker_store, worker_jobs, token, now=now)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        wait_for(lambda: server.started, 30, "the worker to start")
        found = smoke.transcribe(GPU, RemoteRunner(f"http://127.0.0.1:{port}", token))
        if len(found) < EXPECTED_SPEAKERS:
            fail(f"remote: expected two speakers, got {found}")
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        worker_jobs.shutdown()


def wait_done(smoke: Smoke, run_id: str) -> None:
    if not smoke.jobs.wait_finished(run_id, JOB_DEADLINE_S):
        fail(f"transcription did not finish in {JOB_DEADLINE_S:.0f} s")
    status = smoke.jobs.status(run_id)
    if status is None or status.state is not JobState.DONE:
        fail(f"transcription ended as {status}")


def notes_folder(smoke: Smoke) -> Path:
    """Return a folder for saved notes, as a user's Obsidian vault would be."""
    folder = smoke.root / "vault"
    folder.mkdir(exist_ok=True)
    return folder


def check_entry_life(smoke: Smoke, controller: AppController, run_id: str) -> None:
    """Rename, summarize, export, save and archive the note, delete audio and entry, as offered."""
    controller.set_title(run_id, "Meeting 1")
    notes = controller.summarize(run_id)
    if notes.title != "Meeting 1" or notes.summary is None:
        fail(f"summarizing lost the title or wrote no summary: {notes}")
    note = controller.markdown(run_id)
    if "Meeting 1" not in note or "Übersicht" not in note:
        fail("the exported note lacks the title or the summary")
    view = controller.run(run_id)
    counts = view.status.counts if view is not None and view.status is not None else None
    if counts is None or not counts.words or not counts.speakers:
        fail(f"the list would show no words or speakers for the transcribed entry: {counts}")
    controller.set_notes_dir(notes_folder(smoke))
    saved = controller.save_note(run_id)
    if "Meeting 1" not in saved.name or "Übersicht" not in saved.read_text(encoding="utf-8"):
        fail(f"the saved note {saved.name} lacks the title or the summary")
    for archived in (True, False):
        controller.set_archived([run_id], archived=archived)
        if (view := controller.run(run_id)) is None or view.archived is not archived:
            fail(f"archiving set to {archived} did not stick")
    controller.delete_audio(run_id)
    if smoke.store.audio_bytes(run_id) or smoke.store.load_transcript(run_id) is None:
        fail("deleting the audio must free it and keep the transcript")
    controller.delete_run(run_id)
    if any(view.id == run_id for view in controller.runs()):
        fail("the deleted entry is still listed")


def step_flows(smoke: Smoke) -> None:
    """Import a file, transcribe it automatically on the CPU, then rename, summarize, delete."""
    controller = smoke.controller(CPU)
    saved = controller.import_file(smoke.dialog("de"))
    if saved.problem:
        fail(f"the import was not queued: {saved.problem}")
    wait_done(smoke, saved.info.id)
    if controller.details(saved.info.id).words == 0:
        fail("the imported file was transcribed to no words")
    check_entry_life(smoke, controller, saved.info.id)


def step_several(smoke: Smoke) -> None:
    """Import two files, then transcribe, save, archive and delete them together, as selected."""
    controller = smoke.controller(CPU, auto_transcribe=False)
    run_ids = [controller.import_file(smoke.dialog("de")).info.id for _ in range(2)]
    queued = controller.transcribe_all(run_ids)
    if queued.done != tuple(run_ids):
        fail(f"transcribing several left some out: {queued}")
    for run_id in run_ids:
        wait_done(smoke, run_id)
    controller.set_notes_dir(notes_folder(smoke))
    for outcome in (
        controller.save_notes(run_ids),
        controller.set_archived(run_ids, archived=True),
        controller.delete_audio_of(run_ids),
        controller.delete_runs(run_ids),
    ):
        if outcome.done != tuple(run_ids):
            fail(f"an action on several left some out: {outcome}")


def step_recorded(smoke: Smoke) -> None:
    """Record a microphone and a speaker through the controller; Stop transcribes by itself."""
    controller = smoke.controller(CPU)
    controller.refresh_devices()
    for kind in (DeviceKind.INPUT, DeviceKind.OUTPUT):
        if device := next(iter(controller.devices_of(kind)), None):
            controller.toggle_device(device.id)
    controller.start_recording()
    threading.Event().wait(1.5)
    controller.pause_or_resume()
    controller.pause_or_resume()
    threading.Event().wait(1.5)
    saved = controller.stop_recording()
    if saved.problem:
        fail(f"the recording was not queued for transcription: {saved.problem}")
    wait_done(smoke, saved.info.id)
    controller.delete_run(saved.info.id)


def launch_app(argv: list[str]) -> subprocess.Popen[str]:
    # A real process: NiceGUI's ui.run deliberately does nothing inside multiprocessing children.
    return subprocess.Popen(  # noqa: S603 - fixed argv
        [sys.executable, "-m", "pyscribe", *argv], stderr=subprocess.PIPE, text=True
    )


def step_app(smoke: Smoke) -> None:
    settings = smoke.root / "settings.json"
    SettingsStore(settings).save(Settings(save_dir=smoke.root / "app-runs"))
    port = free_port()
    argv = ["--mode", "server", "--port", str(port), "--settings", str(settings)]
    process = launch_app(argv)

    def page_built() -> bool:
        try:
            page = httpx2.get(f"http://127.0.0.1:{port}/", timeout=2)
        except httpx2.HTTPError:
            return False
        return page.is_success and all(s in page.text for s in ("Microphones", "Recordings"))

    try:
        wait_for(page_built, 60, "the app page with its device rows and recordings")
        second = launch_app(argv)
        _, error = second.communicate(timeout=60)
        if second.returncode != 1 or "already running" not in error:
            msg = f"a second app on the same settings was not refused: {second.returncode} {error}"
            raise RuntimeError(msg)
    finally:
        process.terminate()
        process.communicate(timeout=10)


STEPS: dict[str, tuple[str, Callable[[Smoke], None]]] = {
    "devices": ("list microphones and speakers", step_devices),
    "recording": ("record mic + loopback, pause, resume, stop", step_recording),
    "gpu": ("transcribe and separate speakers on the GPU", step_gpu),
    "abort": ("abort a running GPU transcription", step_abort),
    "cpu": ("transcribe and separate speakers on the CPU", step_cpu),
    "english": ("transcribe English on the GPU and the CPU", step_english),
    "remote": ("transcribe on a remote worker over HTTP", step_remote),
    "flows": ("import, auto-transcribe, rename, summarize, save, delete", step_flows),
    "several": ("transcribe, save, archive and delete two recordings together", step_several),
    "recorded": ("record, stop and auto-transcribe via the controller", step_recorded),
    "app": ("start the app, serve the page, refuse a second instance", step_app),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--skip", nargs="*", choices=list(STEPS), default=[])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    root = Path(tempfile.mkdtemp(prefix="pyscribe-smoke-"))
    failed = []
    try:
        smoke = Smoke(root)
        try:
            for name, (description, run_step) in STEPS.items():
                if name in args.skip:
                    print(f"SKIP  {name:9} {description}")
                    continue
                started = time.perf_counter()
                try:
                    run_step(smoke)
                except Exception:
                    logger.exception("step %s failed", name)
                    failed.append(name)
                    print(f"FAIL  {name:9} {description}")
                else:
                    print(f"PASS  {name:9} {description} ({time.perf_counter() - started:.1f} s)")
        finally:
            smoke.jobs.shutdown()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    if failed:
        print("Failed steps:", ", ".join(failed))
        sys.exit(1)
    print("All smoke steps passed.")


if __name__ == "__main__":
    main()
