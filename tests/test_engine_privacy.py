"""The engine process switches off the telemetry of its libraries; the app process is left alone."""

import subprocess
import sys
import time
from pathlib import Path

import pytest

from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine import process
from pyscribe.engine.api import Done, EngineRequest
from pyscribe.engine.process import EngineJob

REQUEST = EngineRequest(tracks=("a.flac",), options=TranscriptionOptions())


def _switches_in_engine() -> str:
    job = EngineJob(REQUEST, "engine_targets:say_telemetry")
    end = time.monotonic() + 120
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
    """On Linux, onnxruntime otherwise writes a device id and a telemetry database to the cache;
    pyannote reports every diarization (duration, speaker settings) to its server."""
    assert _switches_in_engine() == "ORT_DISABLE_TELEMETRY=1,PYANNOTE_METRICS_ENABLED=0"
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_an_explicit_telemetry_choice_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")

    assert _switches_in_engine() == "ORT_DISABLE_TELEMETRY=0,PYANNOTE_METRICS_ENABLED=0"


def test_importing_the_engine_leaves_the_environment_of_the_app_alone() -> None:
    names = sorted(process.TELEMETRY_OFF)
    code = (
        "import os, pyscribe.engine, pyscribe.engine.api, pyscribe.engine.process\n"
        f"print([name for name in {names!r} if name in os.environ])"
    )

    answer = subprocess.run(  # a fresh interpreter: this one has imported the engine already
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )

    assert answer.stdout.strip() == "[]"
