import importlib
import multiprocessing as mp
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from multiprocessing.queues import Queue


def _load_onnxruntime(cache: str, choice: str | None, result: "Queue[str]") -> None:
    os.environ.pop("ORT_DISABLE_TELEMETRY", None)
    if choice is not None:
        os.environ["ORT_DISABLE_TELEMETRY"] = choice
    os.environ["XDG_CACHE_HOME"] = cache
    importlib.import_module("pyscribe.engine.parakeet")
    importlib.import_module("onnxruntime").SessionOptions()
    result.put(os.environ.get("ORT_DISABLE_TELEMETRY", "unset"))


def _telemetry_setting(cache: Path, choice: str | None = None) -> str:
    context = mp.get_context("spawn")  # a fresh interpreter: this one has imported the engine
    result: Queue[str] = context.Queue()
    process = context.Process(target=_load_onnxruntime, args=(str(cache), choice, result))
    process.start()
    setting = result.get(timeout=120)
    process.join(timeout=30)
    return setting


def test_the_engine_turns_off_onnxruntime_telemetry(tmp_path: Path) -> None:
    """On Linux, onnxruntime otherwise writes a device id and a telemetry database to the cache."""
    assert _telemetry_setting(tmp_path) == "1"
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def _import_engine(result: "Queue[str]") -> None:
    os.environ.pop("PYANNOTE_METRICS_ENABLED", None)
    importlib.import_module("pyscribe.engine")
    result.put(os.environ.get("PYANNOTE_METRICS_ENABLED", "unset"))


def test_the_engine_turns_off_pyannote_telemetry() -> None:
    """Otherwise pyannote reports every diarization (duration, speaker settings) to its server."""
    context = mp.get_context("spawn")
    result: Queue[str] = context.Queue()
    process = context.Process(target=_import_engine, args=(result,))
    process.start()
    setting = result.get(timeout=20)
    process.join(timeout=20)

    assert setting == "0"


def test_an_explicit_telemetry_choice_is_kept(tmp_path: Path) -> None:
    assert _telemetry_setting(tmp_path, choice="0") == "0"
