"""Engine targets for process tests; imported by dotted path inside the spawned child."""

import importlib
import logging
import os
import threading
import warnings

import hang_guards
from hang_guards import POLL_S, Sending, joined, started_pid, wait_until

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import Transcript, Utterance, Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import EngineRequest, Keep, Progress, Report
from pyscribe.engine.process import EngineHost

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
    hang_guards.hang()
    raise AssertionError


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


_SERVED = [0]


def served(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    """Says how many jobs this engine process has run; fails or hangs where its track says so."""
    _SERVED[0] += 1
    if request.tracks[0] == "fail.flac":
        msg = "The model ran out of memory."
        raise RuntimeError(msg)
    if request.tracks[0] == "hang.flac":
        return hang(request, report, keep)
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text=f"job {_SERVED[0]}")
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")


STAMPED = 1_000_000_000.5
"""When the library record of `log_then_echo` says it was made."""
THREADS, RECORDS = 4, 50
LONG = "x" * 20_000
"""Past what one write to a pipe carries whole on Linux, so writes from two threads can mix."""
STRAGGLER = "example.straggler"


def _log_on() -> None:
    straggler = logging.getLogger(STRAGGLER)
    while True:
        straggler.warning("still busy %s", LONG)


def flood_after_the_job(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    """Leave a thread that logs on after the job, more than the pipe to the app holds."""
    threading.Thread(target=_log_on, daemon=True).start()
    return echo(request, report, keep)


def flood_during_the_job(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    threading.Thread(target=_log_on, daemon=True).start()
    return hang(request, report, keep)


def log_then_echo(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    """Warn as the libraries in the engine do: through warnings, a logger, and chatter."""
    warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=1)
    library = logging.getLogger("example.library")
    library.handle(
        logging.makeLogRecord(
            {
                "name": library.name,
                "levelno": logging.WARNING,
                "levelname": "WARNING",
                "msg": "Fell back to the processor for %s",
                "args": ("Grüezi.flac",),
                "created": STAMPED,
                "msecs": 500.0,
            }
        )
    )
    library.error("The model file is damaged")
    library.setLevel(logging.INFO)  # as libraries that report their progress do
    library.info("Processing audio with duration 00:10")
    return echo(request, report, keep)


def log_from_threads(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    def chatter(thread: int) -> None:
        for record in range(RECORDS):
            logging.getLogger(f"thread.{thread}").warning("record %d %s", record, LONG)

    threads = [threading.Thread(target=chatter, args=(t,)) for t in range(THREADS)]
    for thread in threads:
        thread.start()
    for step in range(RECORDS):
        report("Working", step / RECORDS)
    for thread in threads:
        joined(thread, what="a thread that logs")
    return echo(request, report, keep)


def fail_and_linger(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    """Fail, but leave a thread that is not a daemon, which keeps the process alive."""
    del request, report, keep
    threading.Thread(target=hang_guards.hang).start()
    msg = "The model ran out of memory."
    raise RuntimeError(msg)


def app_running_a_hanging_job(engine_pids: Sending[int]) -> None:
    request = EngineRequest(tracks=("never-read.flac",), options=TranscriptionOptions())
    job = EngineHost("engine_targets:hang").start(request)
    wait_until(
        lambda: isinstance(job.poll(POLL_S), Progress), what="the hanging job to report progress"
    )
    engine_pids.send(started_pid(job._engine.process))
    hang_guards.hang()


def say_cuts(request: EngineRequest, report: Report, keep: Keep) -> Transcript:
    del report, keep
    said = ", ".join(f"{cut.start_s:g}-{cut.end_s:g}" for cut in request.cuts) or "nothing cut"
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text=said)
    return Transcript(utterances=(utterance,), model=request.options.model, language="de")
