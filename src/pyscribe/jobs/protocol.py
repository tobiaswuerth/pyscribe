"""Wire format shared by the worker server and the app's remote runner (version 1).

POST   /v1/jobs                 multipart: `manifest` (JSON Manifest) + one `files` part per track
GET    /v1/jobs/{id}            -> JobStatus
POST   /v1/jobs/{id}/cancel     -> 202
GET    /v1/jobs/{id}/transcript -> Transcript (409 until done)
DELETE /v1/jobs/{id}            -> 204, cancels and removes the job's files
GET    /v1/health               -> Health (no token needed)
Every other request needs `Authorization: Bearer <token>`.
"""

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
RESERVED_TRACK_NAMES = frozenset(
    name.casefold()
    for name in (INFO_FILE, NOTES_FILE, STATUS_FILE, TRANSCRIPT_JSON, TRANSCRIPT_TXT)
)
"""Files the worker writes into a job's folder itself (compared case-insensitively)."""


class Manifest(BaseModel):
    model_config = STORED

    options: TranscriptionOptions
    tracks: tuple[str, ...] = Field(min_length=1)
    """File names of the uploaded tracks (one `files` part each)."""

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
        return names


class Created(BaseModel):
    id: str


class Health(BaseModel):
    """What a worker says about itself; fields only get added (an older worker sends fewer)."""

    model_config = STORED

    status: str = "ok"
    version: str = ""
    """The PyScribe version the worker runs; empty from a worker that predates this field."""
    hf_token: bool | None = None
    """Whether the worker has a Hugging Face token, which speaker separation needs; None if the
    worker does not say."""
