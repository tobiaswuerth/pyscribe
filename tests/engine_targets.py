"""Engine targets for process tests; imported by dotted path inside the spawned child."""

import importlib
import os
import threading
from typing import TYPE_CHECKING

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import EngineRequest, Progress, Report
from pyscribe.engine.process import EngineJob

if TYPE_CHECKING:
    from multiprocessing.queues import Queue


def echo(request: EngineRequest, report: Report) -> Transcript:
    report("Working", 0.5)
    utterances = tuple(
        Utterance(start=i, end=i + 1, speaker=f"Speaker {i + 1}", text=f"Hallo aus {path}")
        for i, path in enumerate(request.tracks)
    )
    return Transcript(utterances=utterances, model=request.options.model, language="de")


def say_device(request: EngineRequest, report: Report) -> Transcript:
    del report
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text=f"on {request.options.device}")
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")


def boom(request: EngineRequest, report: Report) -> Transcript:
    del request, report
    msg = "Grafikkarte überhitzt"
    raise RuntimeError(msg)


def hang(request: EngineRequest, report: Report) -> Transcript:
    del request
    report("Hanging", 0.1)
    threading.Event().wait(600)
    raise AssertionError


def linger(request: EngineRequest, report: Report) -> Transcript:
    """Finish the job, then hang: a thread that is not a daemon keeps the process alive."""
    threading.Thread(target=threading.Event().wait, args=(600,)).start()
    return echo(request, report)


def say_telemetry(request: EngineRequest, report: Report) -> Transcript:
    """Report the telemetry switches the engine process runs with, after loading ONNX Runtime."""
    del report
    importlib.import_module("pyscribe.engine.parakeet")
    importlib.import_module("onnxruntime").SessionOptions()
    switches = ",".join(
        f"{name}={os.environ.get(name, 'unset')}"
        for name in ("ORT_DISABLE_TELEMETRY", "PYANNOTE_METRICS_ENABLED")
    )
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text=switches)
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")


def explain(request: EngineRequest, report: Report) -> Transcript:
    del request, report
    msg = "Choose another device in the settings."
    raise UserError(msg)


def die(request: EngineRequest, report: Report) -> Transcript:
    del request, report
    os._exit(3)


def app_running_a_hanging_job(engine_pids: "Queue[int]") -> None:
    """Play the app: start an engine, report its pid once it is working, wait to be killed."""
    request = EngineRequest(tracks=("never-read.flac",), options=TranscriptionOptions())
    job = EngineJob(request, "engine_targets:hang")
    while not isinstance(job.poll(1.0), Progress):
        pass
    engine_pids.put(job._process.pid or 0)
    threading.Event().wait(600)
