"""Wire format shared by the worker server and the app's remote runner (version 1).

POST   /v1/jobs                 multipart: `manifest` (JSON Manifest) + one `files` part per track
GET    /v1/jobs/{id}            -> JobStatus
POST   /v1/jobs/{id}/cancel     -> 202
GET    /v1/jobs/{id}/transcript -> Transcript (409 until done)
DELETE /v1/jobs/{id}            -> 204, cancels and removes the job's files
GET    /v1/health               -> {"status": "ok"} (no token needed)
Every other request needs `Authorization: Bearer <token>`.
"""

from pydantic import BaseModel, ConfigDict, Field

from pyscribe.domain.transcription import TranscriptionOptions

API = "/v1"
AUTH_ENV_VAR = "PYSCRIBE_WORKER_TOKEN"


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    options: TranscriptionOptions
    tracks: tuple[str, ...] = Field(min_length=1)
    """File names of the uploaded tracks (one `files` part each)."""


class Created(BaseModel):
    id: str
