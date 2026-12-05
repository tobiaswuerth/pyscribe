"""User settings, stored as JSON in the user's config folder.

Owner: the app, which writes the file whenever a setting changes in the UI.
"""

import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import platformdirs
from pydantic import BaseModel, Field, ValidationError

from pyscribe.domain.formats import STORED
from pyscribe.domain.notes import SummaryModel
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.storage.atomic import write_text_atomic

logger = logging.getLogger(__name__)
_UNKNOWN_VALUE = frozenset({"value_error", "literal_error", "enum"})
"""Validation errors for a well-formed value this version does not offer (a model, a language)."""


def default_settings_path() -> Path:
    return platformdirs.user_config_path("PyScribe", appauthor=False) / "settings.json"


def default_save_dir() -> Path:
    return platformdirs.user_documents_path() / "PyScribe"


class SettingsError(RuntimeError):
    pass


Backend = Literal["local", "remote"]
"""Where jobs run: this PC, or the remote worker (on the device the options choose)."""


class TranscriptionSettings(BaseModel):
    model_config = STORED

    backend: Backend = "local"
    options: TranscriptionOptions = TranscriptionOptions()
    remote_url: str = ""
    remote_token: str = ""
    auto_transcribe: bool = True


class Settings(BaseModel):
    model_config = STORED

    version: Literal[1] = 1
    save_dir: Path = Field(default_factory=default_save_dir)
    selected_devices: tuple[str, ...] = ()
    transcription: TranscriptionSettings = TranscriptionSettings()
    summary_model: SummaryModel = "haiku"


class SettingsStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> Settings:
        if not self.path.exists():
            return Settings()
        try:
            return _load_tolerantly(self.path.read_text(encoding="utf-8-sig"), self.path)
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            msg = f"Cannot read settings file {self.path}: {error}\nFix it or delete it to reset."
            raise SettingsError(msg) from error

    def save(self, settings: Settings) -> None:
        write_text_atomic(self.path, settings.model_dump_json(indent=2))


def _load_tolerantly(text: str, path: Path) -> Settings:
    """Parse settings; a model, language or summary model a newer PyScribe added falls back.

    Within a major version the file only grows, so a value this version does not know comes from a
    newer one: the setting returns to its default (with a warning) instead of blocking the start.
    Anything else wrong with the file is an error.
    """
    try:
        return Settings.model_validate_json(text)
    except ValidationError as error:
        failure = error
    data: dict[str, Any] | None = None
    while True:
        problems = failure.errors()
        if not all(_from_a_newer_version(problem) for problem in problems):
            raise failure
        data = json.loads(text) if data is None else data  # valid JSON, or it raised above
        for problem in problems:
            where = ".".join(str(part) for part in problem["loc"])
            logger.warning(
                "Ignoring %s = %r in %s (%s); using the default.",
                where,
                problem["input"],
                path,
                problem["msg"],
            )
            _drop(data, problem["loc"])
        try:
            return Settings.model_validate(data)
        except ValidationError as error:
            failure = error


def _from_a_newer_version(problem: Mapping[str, Any]) -> bool:
    """Whether a setting holds a value a later 2.x added; the file's own version never does."""
    return problem["type"] in _UNKNOWN_VALUE and problem["loc"][-1] != "version"


def _drop(data: dict[str, Any], location: tuple[int | str, ...]) -> None:
    *parents, key = location
    for parent in parents:
        data = data[str(parent)]
    del data[str(key)]
