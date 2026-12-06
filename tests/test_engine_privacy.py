"""The engine process switches off the telemetry of its libraries; the app process is left alone."""

import importlib
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from engine_targets import say_telemetry
from fakes import WAIT_S

from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine import process
from pyscribe.engine.api import Done, EngineRequest
from pyscribe.engine.process import EngineJob

if TYPE_CHECKING:
    from multiprocessing.queues import Queue

REQUEST = EngineRequest(tracks=("a.flac",), options=TranscriptionOptions())


def _switches_in_engine() -> str:
    job = EngineJob(REQUEST, f"engine_targets:{say_telemetry.__name__}")
    end = time.monotonic() + WAIT_S
    while not job.finished and time.monotonic() < end:
        event = job.poll(0.5)
        if isinstance(event, Done):
            return event.transcript.utterances[0].text
    msg = "the engine did not report in time"
    raise AssertionError(msg)


@pytest.fixture(autouse=True)
def _no_choice_made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in process.TELEMETRY_OFF:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))  # where ONNX Runtime would write


def test_the_engine_turns_off_onnxruntime_and_pyannote_telemetry(tmp_path: Path) -> None:
    """Otherwise ONNX Runtime writes a device id to the cache (Linux) and pyannote phones home."""
    assert _switches_in_engine() == "ORT_DISABLE_TELEMETRY=1,PYANNOTE_METRICS_ENABLED=0"
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_an_explicit_telemetry_choice_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")

    assert _switches_in_engine() == "ORT_DISABLE_TELEMETRY=0,PYANNOTE_METRICS_ENABLED=0"


def _import_what_the_app_imports(result: "Queue[list[str]]") -> None:
    importlib.import_module("pyscribe.engine")
    importlib.import_module("pyscribe.engine.api")
    importlib.import_module("pyscribe.engine.process")
    result.put([name for name in process.TELEMETRY_OFF if name in os.environ])


def test_importing_the_engine_leaves_the_environment_of_the_app_alone() -> None:
    context = mp.get_context("spawn")  # a fresh interpreter: this one has imported the engine
    result: Queue[list[str]] = context.Queue()
    child = context.Process(target=_import_what_the_app_imports, args=(result,))
    child.start()
    changed = result.get(timeout=WAIT_S)
    child.join(timeout=WAIT_S)
    assert not child.is_alive()

    assert changed == []
