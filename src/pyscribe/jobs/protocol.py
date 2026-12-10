"""Wire format shared by the worker server and the app's remote runner (version 1).

POST   /v1/jobs                 multipart: `manifest` (JSON Manifest) + one `files` part per track
GET    /v1/jobs/{id}            -> JobStatus
POST   /v1/jobs/{id}/cancel     -> 202
GET    /v1/jobs/{id}/transcript -> Transcript (409 until done, 410 if it is missing or damaged)
DELETE /v1/jobs/{id}            -> 204, cancels and removes the job's files
GET    /v1/health               -> Health (no token needed)
Every other request needs `Authorization: Bearer <token>`.
"""

import re
import unicodedata
from collections import Counter

from pydantic import BaseModel, Field, field_validator

from pyscribe.domain.formats import STORED
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.storage.runs import (
    INFO_FILE,
    NOTES_FILE,
    STATUS_FILE,
    TRANSCRIPT_JSON,
    TRANSCRIPT_TXT,
)

API = "/v1"
AUTH_ENV_VAR = "PYSCRIBE_WORKER_TOKEN"
# Unassigned at IANA and below the Windows dynamic port range (49152 and up).
DEFAULT_PORT = 41738
MAX_TRACK_NAME = 128
MAX_NAME_BYTES = 255
"""What ext4 and APFS hold; NTFS holds 255 UTF-16 units, never more than the UTF-8 bytes."""
RESERVED_TRACK_NAMES = frozenset(
    name.casefold()
    for name in (INFO_FILE, NOTES_FILE, STATUS_FILE, TRANSCRIPT_JSON, TRANSCRIPT_TXT)
)
_PORTABLE_NAME = re.compile(r'[^<>:"/\\|?*\x00-\x1f]*[^<>:"/\\|?*\x00-\x1f. ]')
_DEVICE_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
    + [f"{port}{n}" for port in ("COM", "LPT") for n in [*range(10), "¹", "²", "³"]]
)


class Manifest(BaseModel):
    model_config = STORED

    options: TranscriptionOptions
    tracks: tuple[str, ...] = Field(min_length=1)

    @field_validator("tracks")
    @classmethod
    def _usable_track_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        for name in names:
            if len(name) > MAX_TRACK_NAME:
                msg = f"Track file names are limited to {MAX_TRACK_NAME} characters."
                raise ValueError(msg)
            if name.casefold() in RESERVED_TRACK_NAMES:
                msg = f"Track file name {name!r} is reserved for the job's own files; rename it."
                raise ValueError(msg)
            if not _portable(name):
                msg = f"Track file name {name!r} cannot be stored on every system; rename it."
                raise ValueError(msg)
        folded = Counter(_caseless(name) for name in names)
        if any(count > 1 for count in folded.values()):
            msg = "Track file names must differ by more than case or the form of their accents."
            raise ValueError(msg)
        return names


def _caseless(name: str) -> str:
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _portable(name: str) -> bool:
    # Windows writes `a.json.` and `a.json::$DATA` into `a.json`, and `nul.flac` to no file.
    try:
        size = len(name.encode("utf-8"))
    except UnicodeEncodeError:  # a lone surrogate, which no file system stores
        return False
    return (
        size <= MAX_NAME_BYTES
        and _PORTABLE_NAME.fullmatch(name) is not None
        and name.split(".", maxsplit=1)[0].rstrip(" ").upper() not in _DEVICE_NAMES
    )


class Created(BaseModel):
    id: str


class Health(BaseModel):
    """Fields only get added: an older worker sends fewer."""

    model_config = STORED

    status: str = "ok"
    version: str = ""
    """Empty from a worker that predates this field."""
    hf_token: bool | None = None
    """Speaker separation needs the token; None if the worker does not say."""
