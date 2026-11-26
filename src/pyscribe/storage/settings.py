"""User settings, stored as JSON in the user's config folder.

Owner: the app, which writes the file whenever a setting changes in the UI.
"""

from pathlib import Path
from typing import Literal

import platformdirs
from pydantic import BaseModel, ConfigDict, ValidationError

from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.storage.atomic import write_text_atomic


def default_settings_path() -> Path:
    return platformdirs.user_config_path("PyScribe", appauthor=False) / "settings.json"


def default_save_dir() -> Path:
    return platformdirs.user_documents_path() / "PyScribe"


class SettingsError(RuntimeError):
    pass


class TranscriptionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: Literal["local", "remote"] = "local"
    options: TranscriptionOptions = TranscriptionOptions()
    remote_url: str = ""
    remote_token: str = ""
    auto_transcribe: bool = True


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    save_dir: Path = default_save_dir()
    selected_devices: tuple[str, ...] = ()
    transcription: TranscriptionSettings = TranscriptionSettings()


class SettingsStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> Settings:
        if not self.path.exists():
            return Settings()
        try:
            return Settings.model_validate_json(self.path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as error:
            msg = f"Cannot read settings file {self.path}: {error}\nFix it or delete it to reset."
            raise SettingsError(msg) from error

    def save(self, settings: Settings) -> None:
        write_text_atomic(self.path, settings.model_dump_json(indent=2))
