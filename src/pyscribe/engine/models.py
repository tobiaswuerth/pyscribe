# Downloads go to the Hugging Face cache; Whisper fine-tunes published only in Transformers format
# are converted once to CTranslate2 under <user cache>/PyScribe/models.

import os
import shutil
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import platformdirs

from pyscribe.domain.held import retry_while_held
from pyscribe.domain.transcription import ModelPreset

STALE_PARTIAL_S = 6 * 3600.0
MOVE_ATTEMPTS = 20
MOVE_DELAY_S = 0.5
"""A virus scanner reads a new model's gigabytes before it lets go of them."""
"""A staging folder nothing was written to for this long was left by an engine that is gone."""
Converter = Callable[[str, Path], None]
"""Converts the Hugging Face repo (first argument) into the given empty folder."""


def models_dir() -> Path:
    return platformdirs.user_cache_path("PyScribe", appauthor=False) / "models"


def whisper_model_path(preset: ModelPreset, *, root: Path | None = None) -> str:
    if not preset.needs_conversion:
        return preset.source
    return str((root or models_dir()) / "ct2" / preset.source.replace("/", "--"))


def ensure_converted(
    preset: ModelPreset,
    convert: Converter,
    *,
    root: Path | None = None,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    # Conversion writes to a staging folder that is renamed into place only when complete, so an
    # interrupted conversion never leaves a half-written model behind.
    path = whisper_model_path(preset, root=root)
    if not preset.needs_conversion:
        return path
    target = Path(path)
    staging = target.with_name(f"{target.name}.partial-{os.getpid()}")
    # Leftovers of engines that were aborted mid-conversion (terminated, so they never cleaned
    # up), also once a retry has finished the model. The app's and a worker's engines share this
    # folder: only stale ones are removed.
    for leftover in target.parent.glob(f"{target.name}.partial-*"):
        if leftover == staging or _is_stale(leftover, now()):
            shutil.rmtree(leftover, ignore_errors=True)
    if (target / "model.bin").exists():
        return path
    staging.mkdir(parents=True)
    try:
        convert(preset.source, staging)
        _move_into_place(staging, target, sleep)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return path


def _is_stale(folder: Path, now: float) -> bool:
    try:
        newest = max(entry.stat().st_mtime for entry in (folder, *folder.rglob("*")))
    except OSError:
        return False  # its engine is changing it right now
    return now - newest > STALE_PARTIAL_S


def _move_into_place(staging: Path, target: Path, sleep: Callable[[float], None]) -> None:
    move = partial(_move_unless_done, staging, target)
    try:
        retry_while_held(move, attempts=MOVE_ATTEMPTS, delay_s=MOVE_DELAY_S, sleep=sleep)
    except OSError:
        if not (target / "model.bin").exists():
            raise


def _move_unless_done(staging: Path, target: Path) -> None:
    if (target / "model.bin").exists():
        return  # another engine converted the same model meanwhile; its result is as good as ours
    if target.exists():
        # Engines rename only complete models into place: a folder without one is a broken
        # leftover, which would block every rename onto it.
        shutil.rmtree(target)
    staging.replace(target)
