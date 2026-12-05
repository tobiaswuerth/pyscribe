"""Where model files live.

Downloads go to the Hugging Face cache; Whisper fine-tunes published only in Transformers format
are converted once to CTranslate2 under <user cache>/PyScribe/models.

Owner of that folder: this module (written only by `ensure_converted`). Deleting it forces a fresh
conversion on next use.
"""

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import platformdirs

from pyscribe.domain.transcription import ModelPreset

STALE_PARTIAL_S = 6 * 3600.0
"""A staging folder nothing was written to for this long was left by an engine that is gone."""
Converter = Callable[[str, Path], None]
"""Converts the Hugging Face repo (first argument) into the given empty folder."""


def models_dir() -> Path:
    return platformdirs.user_cache_path("PyScribe", appauthor=False) / "models"


def whisper_model_path(preset: ModelPreset, *, root: Path | None = None) -> str:
    """Local CTranslate2 folder for presets that need conversion, else the repo id itself."""
    if not preset.needs_conversion:
        return preset.source
    return str((root or models_dir()) / "ct2" / preset.source.replace("/", "--"))


def ensure_converted(preset: ModelPreset, convert: Converter, *, root: Path | None = None) -> str:
    """Return a path faster-whisper can load, converting first if needed.

    Conversion writes to a staging folder that is renamed into place only when complete, so an
    interrupted conversion never leaves a half-written model behind.
    """
    path = whisper_model_path(preset, root=root)
    if not preset.needs_conversion:
        return path
    target = Path(path)
    staging = target.with_name(f"{target.name}.partial-{os.getpid()}")
    # Leftovers of engines that were aborted mid-conversion (terminated, so they never cleaned
    # up), also once a retry has finished the model. The app's and a worker's engines share this
    # folder: only stale ones are removed.
    for leftover in target.parent.glob(f"{target.name}.partial-*"):
        if leftover == staging or _is_stale(leftover):
            shutil.rmtree(leftover, ignore_errors=True)
    if (target / "model.bin").exists():
        return path
    staging.mkdir(parents=True)
    try:
        convert(preset.source, staging)
        _move_into_place(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return path


def _is_stale(folder: Path) -> bool:
    try:
        newest = max(entry.stat().st_mtime for entry in (folder, *folder.rglob("*")))
    except OSError:
        return False  # its engine is changing it right now
    return time.time() - newest > STALE_PARTIAL_S


def _move_into_place(staging: Path, target: Path) -> None:
    try:
        staging.replace(target)
    except OSError:
        if not (target / "model.bin").exists():
            raise
        # Another engine converted the same model meanwhile; its result is as good as ours.
