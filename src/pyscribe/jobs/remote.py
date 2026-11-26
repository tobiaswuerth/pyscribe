"""Runs jobs on a remote PyScribe worker (see `jobs.protocol` for the API)."""

import logging
import threading
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import httpx2
from pydantic import ValidationError

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Failed, Progress
from pyscribe.jobs.protocol import API, Created, Manifest

STATUS_EVERY_S = 1.0
OUTAGE_LIMIT_S = 120.0
"""How long the worker may be unreachable during a job before the job is failed."""
TIMEOUT = httpx2.Timeout(30.0, connect=10.0)
logger = logging.getLogger(__name__)


class RemoteError(RuntimeError):
    pass


def _check(response: httpx2.Response, action: str) -> httpx2.Response:
    if response.status_code == httpx2.codes.UNAUTHORIZED:
        msg = "The remote worker rejected the token. Check the token in the settings."
        raise RemoteError(msg)
    if response.is_error:
        msg = f"The remote worker could not {action}: HTTP {response.status_code} {response.text}"
        raise RemoteError(msg)
    return response


class RemoteRunner:
    def __init__(
        self, url: str, token: str, client: Callable[[], httpx2.Client] | None = None
    ) -> None:
        if not url.startswith(("http://", "https://")):
            msg = f"Remote worker URL must start with http:// or https://, got {url!r}."
            raise ValueError(msg)
        self._url = url.rstrip("/") + API
        self._token = token
        self._client = client or (lambda: httpx2.Client(timeout=TIMEOUT))

    @property
    def name(self) -> str:
        return "remote"

    def start(self, run_dir: Path, info: RunInfo, options: TranscriptionOptions) -> "RemoteJob":
        manifest = Manifest(
            options=options,
            tracks=tuple(t.file for t in info.tracks),
        )
        client = self._client()
        client.headers["Authorization"] = f"Bearer {self._token}"
        try:
            with ExitStack() as files:
                parts = [
                    ("files", (t.file, files.enter_context((run_dir / t.file).open("rb"))))
                    for t in info.tracks
                ]
                response = client.post(
                    f"{self._url}/jobs", data={"manifest": manifest.model_dump_json()}, files=parts
                )
            created = Created.model_validate_json(_check(response, "accept the job").content)
        except (httpx2.HTTPError, ValidationError) as error:
            client.close()
            msg = f"Cannot reach the remote worker at {self._url}: {error}"
            raise RemoteError(msg) from error
        except BaseException:
            client.close()
            raise
        return RemoteJob(client, f"{self._url}/jobs/{created.id}")


class RemoteJob:
    def __init__(self, client: httpx2.Client, url: str) -> None:
        self._client = client
        self._url = url
        self._finished = False
        self._last_check = 0.0
        self._unreachable_since: float | None = None
        self._wait = threading.Event()

    @property
    def finished(self) -> bool:
        return self._finished

    def poll(self, timeout: float) -> EngineEvent | None:
        if self._finished:
            return None
        self._wait.wait(timeout)
        if monotonic() - self._last_check < STATUS_EVERY_S:
            return None
        self._last_check = monotonic()
        try:
            status = JobStatus.model_validate_json(
                _check(self._client.get(self._url), "report").content
            )
        except httpx2.HTTPError as error:
            return self._outage(error)
        self._unreachable_since = None
        event = self._event(status)
        if isinstance(event, Done | Failed):
            self._close(delete=True)
        return event

    def cancel(self) -> None:
        if self._finished:
            return
        try:
            _check(self._client.post(f"{self._url}/cancel"), "cancel the job")
        except (httpx2.HTTPError, RemoteError):
            logger.exception("Cancelling the remote job %s failed", self._url)
        self._close(delete=True)

    def _event(self, status: JobStatus) -> EngineEvent | None:
        match status.state:
            case JobState.QUEUED:
                return Progress("Waiting on the remote worker", 0.0)
            case JobState.RUNNING:
                return Progress(f"{status.stage} (remote)", status.progress)
            case JobState.DONE:
                body = _check(self._client.get(f"{self._url}/transcript"), "send the transcript")
                return Done(Transcript.model_validate_json(body.content))
            case JobState.FAILED:
                return Failed(f"Remote worker: {status.error}")
            case JobState.CANCELLED:
                return Failed("The job was cancelled on the remote worker.")

    def _outage(self, error: httpx2.HTTPError) -> EngineEvent | None:
        now = monotonic()
        if self._unreachable_since is None:
            self._unreachable_since = now
        if now - self._unreachable_since < OUTAGE_LIMIT_S:
            logger.warning("Remote worker unreachable, will retry: %s", error)
            return None
        self._close(delete=False)
        return Failed(f"Lost the remote worker for {OUTAGE_LIMIT_S:.0f} s: {error}")

    def _close(self, *, delete: bool) -> None:
        self._finished = True
        if delete:
            try:
                self._client.delete(self._url)
            except httpx2.HTTPError:
                logger.exception("Could not delete the finished job %s on the worker", self._url)
        self._client.close()
