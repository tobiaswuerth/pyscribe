import importlib
import multiprocessing as mp
import sys

from hang_guards import WAIT_S, Sending, received

HEAVY = ("torch", "faster_whisper", "pyannote", "onnx_asr", "transformers", "ctranslate2")


def _loaded_heavy_modules(result: Sending[list[str]]) -> None:
    importlib.import_module("pyscribe.app")
    importlib.import_module("pyscribe.worker.server")
    result.send(sorted(m for m in HEAVY if m in sys.modules))


def test_starting_the_app_does_not_load_ml_libraries() -> None:
    context = mp.get_context("spawn")  # a fresh interpreter, unaffected by other tests' imports
    answers, result = context.Pipe(duplex=False)
    process = context.Process(target=_loaded_heavy_modules, args=(result,))
    process.start()
    loaded: list[str] = received(answers)
    process.join(timeout=WAIT_S)
    assert not process.is_alive()

    assert loaded == []
