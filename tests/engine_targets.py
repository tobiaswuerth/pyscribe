"""Engine targets for process tests; imported by dotted path inside the spawned child."""

import os
import threading

from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.engine.api import EngineRequest, Report


def echo(request: EngineRequest, report: Report) -> Transcript:
    report("Working", 0.5)
    utterances = tuple(
        Utterance(start=i, end=i + 1, speaker=f"Speaker {i + 1}", text=f"Hallo aus {path}")
        for i, path in enumerate(request.tracks)
    )
    return Transcript(utterances=utterances, model=request.options.model, language="de")


def boom(request: EngineRequest, report: Report) -> Transcript:
    del request, report
    msg = "Grafikkarte überhitzt"
    raise RuntimeError(msg)


def hang(request: EngineRequest, report: Report) -> Transcript:
    del request
    report("Hanging", 0.1)
    threading.Event().wait(600)
    raise AssertionError


def die(request: EngineRequest, report: Report) -> Transcript:
    del request, report
    os._exit(3)
