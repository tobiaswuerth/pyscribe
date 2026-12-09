"""Importing the app loads no machine-learning library."""

import importlib
import multiprocessing as mp
import sys
from typing import TYPE_CHECKING

from fakes import WAIT_S

if TYPE_CHECKING:
    from multiprocessing.queues import Queue


HEAVY = ("torch", "faster_whisper", "pyannote", "onnx_asr", "transformers", "ctranslate2")


def _loaded_heavy_modules(result: "Queue[list[str]]") -> None:
    importlib.import_module("pyscribe.app")
    importlib.import_module("pyscribe.worker.server")
    result.put(sorted(m for m in HEAVY if m in sys.modules))


def test_starting_the_app_does_not_load_ml_libraries() -> None:
    context = mp.get_context("spawn")  # a fresh interpreter, unaffected by other tests' imports
    result: Queue[list[str]] = context.Queue()
    process = context.Process(target=_loaded_heavy_modules, args=(result,))
    process.start()
    loaded = result.get(timeout=WAIT_S)
    process.join(timeout=WAIT_S)
    assert not process.is_alive()

    assert loaded == []
