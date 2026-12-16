import secrets
import threading

import uvicorn
from fleurs import clips, normalise
from smoke_support import (
    ALIGNMENT_TOLERANCE_S,
    CPU,
    DURATION_TOLERANCE_S,
    ENGLISH,
    EXPECTED_SPEAKERS,
    GPU,
    RECOGNISED_SHARE,
    RECORDED_S,
    Smoke,
    fail,
    free_port,
    now,
    wait_for,
)

from pyscribe.audio.importer import import_audio
from pyscribe.audio.platform import default_backend
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.jobs import JobState
from pyscribe.engine.audio_io import SAMPLE_RATE, decode_mono_16k
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.runs import RunStore
from pyscribe.worker.server import Outside, create_app


def step_devices(smoke: Smoke) -> None:
    devices = default_backend().list_devices()
    inputs = [d.name for d in devices if d.kind is DeviceKind.INPUT]
    outputs = [d.name for d in devices if d.kind is DeviceKind.OUTPUT]
    print(f"      microphones: {inputs or 'none connected'}; speakers: {outputs}")
    if not outputs:
        fail("no speaker found; Windows lists no audio output device")
    del smoke


def step_recording(smoke: Smoke) -> None:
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
    recorder = Recorder(backend, RunFiles(smoke.store, wall_clock=now))
    recorder.start(chosen)
    threading.Event().wait(1.5)
    recorder.pause()
    threading.Event().wait(1.0)
    recorder.resume()
    threading.Event().wait(1.5)
    info = recorder.stop()
    run_dir = smoke.store.folders.run_dir(info.id)
    lengths = [len(decode_mono_16k(run_dir / t.file)) / SAMPLE_RATE for t in info.tracks]
    if abs(info.duration_s - RECORDED_S) > DURATION_TOLERANCE_S:
        fail(f"duration {info.duration_s:.2f} s, expected about {RECORDED_S} s")
    if max(lengths) - min(lengths) > ALIGNMENT_TOLERANCE_S:
        fail(f"tracks differ in length: {lengths}")


def step_gpu(smoke: Smoke) -> None:
    found = smoke.transcribe(GPU, LocalRunner(smoke.engine))
    if len(found) < EXPECTED_SPEAKERS:
        fail(f"expected two speakers, got {found}")
    transcript = smoke.store.load_transcript(smoke.run_id)
    if transcript is None or "Wissenschaft" not in " ".join(u.text for u in transcript.utterances):
        fail("expected the German sentence about 'Wissenschaft'")


def step_abort(smoke: Smoke) -> None:
    smoke.jobs.enqueue(smoke.run_id, GPU, LocalRunner(smoke.engine))

    def running() -> bool:
        status = smoke.jobs.watch.status(smoke.run_id)
        return status is not None and status.state is JobState.RUNNING

    wait_for(running, 60, "the job to start")
    smoke.jobs.cancel(smoke.run_id)
    if not smoke.jobs.watch.wait_finished(smoke.run_id, 20):
        fail("abort took longer than 20 s")
    status = smoke.jobs.watch.status(smoke.run_id)
    if status is None or status.state is not JobState.CANCELLED:
        fail(f"aborted job ended as {status}")


def step_cpu(smoke: Smoke) -> None:
    smoke.transcribe(CPU, LocalRunner(smoke.engine))


def step_english(smoke: Smoke) -> None:
    run_id = import_audio(smoke.store, smoke.dialog("en"), now()).id
    expected = set(normalise(clips("en")[0].text).split())
    for options in ENGLISH:
        found = smoke.transcribe(options, LocalRunner(smoke.engine), run_id)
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
    worker_engine = EngineHost()
    app = create_app(
        worker_store, worker_jobs, token, engine=worker_engine, outside=Outside(now=now)
    )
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
        worker_engine.close()
