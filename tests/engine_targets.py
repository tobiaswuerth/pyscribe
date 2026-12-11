"""Engine targets for process tests; imported by dotted path inside the spawned child."""

import importlib
import os
import threading

from hang_guards import WAIT_S, Sending

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import Transcript, Utterance, Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import EngineRequest, Keep, Progress, Report
from pyscribe.engine.process import EngineJob

HALLO = Word(start=0.0, end=1.0, text="Hallo")


def echo(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    report("Working", 0.5, 0.25)
    keep([HALLO])
    utterances = tuple(
        Utterance(start=i, end=i + 1, speaker=f"Speaker {i + 1}", text=f"Hallo aus {path}")
        for i, path in enumerate(request.tracks)
    )
    return Transcript(utterances=utterances, model=request.options.model, language="de")


def recognize_then_fail(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del request, report
    keep([HALLO])
    msg = "The speaker model is missing."
    raise UserError(msg)


def keep_unstorable_words(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    """Keep a word whose time is no number, then finish the job."""
    keep([Word(start=float("nan"), end=1.0, text="Hallo")])
    return echo(request, report, keep)


def say_recognized(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    """Transcribes into the words it was given, or says there were none."""
    del report, keep
    words = request.recognized
    text = " ".join(w.text for w in words) if words is not None else "nothing recognized before"
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text=text)
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")


def say_device(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del keep
    del report
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text=f"on {request.options.device}")
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")


def fails_on_the_apple_gpu(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del keep
    del report
    if request.apple_gpu:
        msg = "Metal ran out of memory"
        raise RuntimeError(msg)
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text="on the processor")
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")


def boom(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del keep
    del request, report
    msg = "Grafikkarte überhitzt"
    raise RuntimeError(msg)


def hang(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del keep
    del request
    report("Hanging", 0.1)
    threading.Event().wait(600)
    raise AssertionError


def linger(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    """Finish the job, then hang: a thread that is not a daemon keeps the process alive."""
    threading.Thread(target=threading.Event().wait, args=(600,)).start()
    return echo(request, report, keep)


def say_telemetry(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del keep
    del report
    importlib.import_module("pyscribe.engine.parakeet")
    importlib.import_module("onnxruntime").SessionOptions()
    switches = ",".join(
        f"{name}={os.environ.get(name, 'unset')}"
        for name in ("ORT_DISABLE_TELEMETRY", "PYANNOTE_METRICS_ENABLED")
    )
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text=switches)
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")


def explain(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del keep
    del request, report
    msg = "Choose another device in the settings."
    raise UserError(msg)


def die(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del keep
    del request, report
    os._exit(3)


def app_running_a_hanging_job(engine_pids: Sending[int]) -> None:
    request = EngineRequest(tracks=("never-read.flac",), options=TranscriptionOptions())
    job = EngineJob(request, "engine_targets:hang")
    while not isinstance(job.poll(WAIT_S), Progress):
        pass
    engine_pids.send(job._process.pid or 0)
    threading.Event().wait(600)
