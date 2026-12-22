"""Wire format shared by the worker server and the app's remote runner (version 1).

POST   /v1/jobs                 multipart: `manifest` (JSON Manifest) + one `files` part per track
GET    /v1/jobs/{id}            -> JobStatus
POST   /v1/jobs/{id}/cancel     -> 202
GET    /v1/jobs/{id}/transcript -> Transcript (409 until done, 410 if it is missing or damaged)
DELETE /v1/jobs/{id}            -> 204, cancels and removes the job's files
GET    /v1/health               -> Health (no token needed)
Every other request needs `Authorization: Bearer <token>`.
"""

from collections import Counter

from pydantic import BaseModel, Field, field_validator

from pyscribe.domain.cuts import Cuts
from pyscribe.domain.file_names import caseless, track_name_problem
from pyscribe.domain.formats import STORED
from pyscribe.domain.transcription import TranscriptionOptions

API = "/v1"
AUTH_ENV_VAR = "PYSCRIBE_WORKER_TOKEN"
# Unassigned at IANA and below the Windows dynamic port range (49152 and up).
DEFAULT_PORT = 41738
MAX_TRACK_NAME = 128


def fits_a_header(token: str) -> bool:
    return token.isascii() and token.isprintable()


class Manifest(BaseModel):
    model_config = STORED

    options: TranscriptionOptions
    tracks: tuple[str, ...] = Field(min_length=1)
    cuts: Cuts = ()
    """An older worker leaves them in; the app leaves their lines out of what it shows."""

    @field_validator("tracks")
    @classmethod
    def _usable_track_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        for name in names:
            if len(name) > MAX_TRACK_NAME:
                msg = f"Track file names are limited to {MAX_TRACK_NAME} characters."
                raise ValueError(msg)
            if (problem := track_name_problem(name)) is not None:
                raise ValueError(problem)
        folded = Counter(caseless(name) for name in names)
        if any(count > 1 for count in folded.values()):
            msg = "Track file names must differ by more than case or the form of their accents."
            raise ValueError(msg)
        return names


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
