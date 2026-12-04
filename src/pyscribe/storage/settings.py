"""User settings, stored as JSON in the user's config folder.

Owner: the app, which writes the file whenever a setting changes in the UI.
"""

from pathlib import Path
from typing import Literal

import platformdirs
from pydantic import BaseModel, Field, ValidationError

from pyscribe.domain.formats import STORED
from pyscribe.domain.notes import SummaryModel
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.storage.atomic import write_text_atomic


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
            return Settings.model_validate_json(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            msg = f"Cannot read settings file {self.path}: {error}\nFix it or delete it to reset."
            raise SettingsError(msg) from error

    def save(self, settings: Settings) -> None:
        write_text_atomic(self.path, settings.model_dump_json(indent=2))
