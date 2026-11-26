"""Checks on the repository itself and on import side effects."""

import importlib
import multiprocessing as mp
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from multiprocessing.queues import Queue

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".pyi", ".toml", ".md", ".json", ".yaml", ".yml", ".txt", ".cfg"}
SKIP_DIRS = {".venv", ".git", ".bench", "recordings", "__pycache__", ".mypy_cache", ".ruff_cache"}
# What umlauts and dashes turn into when UTF-8 is read as cp1252 and saved again (PowerShell 5.1).
MOJIBAKE = tuple(c.encode().decode("cp1252") for c in "äöüßéÄÖÜ\N{EN DASH}")


def _text_files() -> list[Path]:
    return [
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.suffix in TEXT_SUFFIXES
        and not SKIP_DIRS.intersection(p.relative_to(ROOT).parts)
    ]


@pytest.mark.parametrize("path", _text_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_text_files_are_clean_utf8(path: Path) -> None:
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM: rewrite the file without it"
    text = data.decode("utf-8")  # raises if the file is not UTF-8
    found = [m for m in MOJIBAKE if m in text]
    assert not found, f"mis-encoded characters {found}: the file was saved in the wrong encoding"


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
    loaded = result.get(timeout=120)
    process.join(timeout=30)

    assert loaded == []
