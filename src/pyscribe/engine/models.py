"""Where model files live.

Downloads go to the Hugging Face cache; Whisper fine-tunes published only in Transformers format
are converted once to CTranslate2 under <user cache>/PyScribe/models.

Owner of that folder: this module (written only by `ensure_converted`). Deleting it forces a fresh
conversion on next use.
"""

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import platformdirs

from pyscribe.domain.transcription import ModelPreset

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
    if not preset.needs_conversion or (Path(path) / "model.bin").exists():
        return path
    target = Path(path)
    # Leftovers of engines that were aborted mid-conversion (terminated, so they never cleaned
    # up). Only one engine converts at a time: jobs run one after another.
    for leftover in target.parent.glob(f"{target.name}.partial-*"):
        shutil.rmtree(leftover, ignore_errors=True)
    staging = target.with_name(f"{target.name}.partial-{os.getpid()}")
    staging.mkdir(parents=True)
    try:
        convert(preset.source, staging)
        staging.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return path
