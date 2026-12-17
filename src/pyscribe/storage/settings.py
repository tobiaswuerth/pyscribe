import json
import logging
from collections.abc import MutableMapping
from pathlib import Path
from typing import Literal

import platformdirs
from pydantic import BaseModel, Field, ValidationError

from pyscribe.domain.formats import STORED
from pyscribe.domain.retention import AudioRule
from pyscribe.domain.summaries import CLAUDE_DEFAULT_MODEL, SummaryTool
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.storage.atomic import write_text_atomic

logger = logging.getLogger(__name__)
_UNKNOWN_VALUE = frozenset({"value_error", "literal_error", "enum"})
"""Validation errors for a well-formed value this version does not offer (a model, a language)."""
_DEVICES = frozenset(device.value for device in ComputeDevice)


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
    apple_gpu: bool = True
    """On a Mac with Apple Silicon, transcribe on its GPU first; elsewhere it has no effect."""
    apple_gpu_off_because: str = ""


class PanelState(BaseModel):
    model_config = STORED

    width: int
    open: bool = True


class PanelLayout(BaseModel):
    model_config = STORED

    recordings: PanelState = PanelState(width=288)
    recorder: PanelState = PanelState(width=272)


WIDEST_WINDOW = 100_000
"""More logical pixels than any screen has; a larger size is damage, not a window."""


class WindowState(BaseModel):
    model_config = STORED

    width: int = Field(ge=1, le=WIDEST_WINDOW)
    height: int = Field(ge=1, le=WIDEST_WINDOW)
    maximized: bool = False


class Settings(BaseModel):
    model_config = STORED

    version: Literal[1] = 1
    save_dir: Path = Field(default_factory=default_save_dir)
    selected_devices: tuple[str, ...] = ()
    transcription: TranscriptionSettings = TranscriptionSettings()
    summary_model: str = CLAUDE_DEFAULT_MODEL
    """Claude Code's model for summaries: an alias such as haiku, or a full model id."""
    notes_dir: Path | None = None
    """The first of notes_dirs, kept here for PyScribe 2.2, which knows this one folder only."""
    notes_dirs: tuple[Path, ...] = ()
    """Latest first."""
    summary_tool: SummaryTool = "claude"
    summary_tool_models: dict[str, str] = Field(default_factory=dict[str, str])
    """The model of each tool other than Claude Code, by tool; none for the tool's own default."""
    summary_command: str = ""
    auto_summarize: bool = False
    delete_audio_after: AudioRule = "never"
    layout: PanelLayout = PanelLayout()
    window: WindowState | None = None
    check_updates: bool = True
    skipped_version: str | None = None
    """A release the user hid; the next one shows again."""


class SettingsStore:
    def __init__(self, path: Path, default_device: ComputeDevice | None = None) -> None:
        # `default_device` is the device a computer that stored none gets (the model's default if
        # None): the first start chooses it once, and from then on the stored choice rules.
        self.path = path
        self._default_device = default_device

    def load(self) -> Settings:
        if not self.path.exists():
            return self._with_default_device(Settings(), stored=False)
        try:
            text = self.path.read_text(encoding="utf-8-sig")
            return self._with_default_device(
                _load_tolerantly(text, self.path), stored=_stores_a_device(text)
            )
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            msg = f"Cannot read settings file {self.path}: {error}\nFix it or delete it to reset."
            raise SettingsError(msg) from error

    def _with_default_device(self, settings: Settings, *, stored: bool) -> Settings:
        if stored or self._default_device is None:
            return settings
        options = settings.transcription.options.model_copy(update={"device": self._default_device})
        transcription = settings.transcription.model_copy(update={"options": options})
        return settings.model_copy(update={"transcription": transcription})

    def save(self, settings: Settings) -> None:
        write_text_atomic(self.path, settings.model_dump_json(indent=2))


def _stores_a_device(text: str) -> bool:
    # One this version does not know was dropped: then this computer's default takes its place.
    options = (json.loads(text).get("transcription") or {}).get("options")
    return isinstance(options, dict) and options.get("device") in _DEVICES


type _JsonObject = MutableMapping[str, _JsonObject]
"""The JSON objects on the way to a value pydantic rejected, which it locates inside objects."""


def _load_tolerantly(text: str, path: Path) -> Settings:
    # Within a major version the file only grows, so a value this version does not know comes from a
    # newer one: the setting returns to its default (with a warning) instead of blocking the start.
    # Anything else wrong with the file is an error.
    try:
        return Settings.model_validate_json(text)
    except ValidationError as error:
        problems = error.errors()
        if not all(_from_a_newer_version(p["type"], p["loc"], p["input"]) for p in problems):
            raise
    data: _JsonObject = json.loads(text)  # valid JSON, or it raised above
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
    return Settings.model_validate(data)


def _from_a_newer_version(kind: str, location: tuple[int | str, ...], value: object) -> bool:
    """Whether a setting holds a value a later release added; the file's own version never does.

    Every such value is text: a list or a number where a model or device belongs is damage.
    """
    return kind in _UNKNOWN_VALUE and isinstance(value, str) and location[-1] != "version"


def _drop(data: _JsonObject, location: tuple[int | str, ...]) -> None:
    *parents, key = location
    for parent in parents:
        data = data[str(parent)]
    del data[str(key)]
