"""Runs jobs on a remote PyScribe worker (see `jobs.protocol` for the API)."""

import io
import logging
import queue
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Literal, assert_type

import httpx2
from pydantic import ValidationError

from pyscribe import __version__
from pyscribe.domain.errors import UserError
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Failed, Progress
from pyscribe.jobs.protocol import API, Created, Health, Manifest
from pyscribe.jobs.runners import CancelSignal

TIMEOUT = httpx2.Timeout(30.0, connect=10.0)
UPLOAD_TIMEOUT = httpx2.Timeout(30.0, connect=10.0, read=600.0)
"""The worker answers an upload only after storing it, which takes a while for long recordings."""
CANCEL_TIMEOUT = httpx2.Timeout(5.0)
"""For the requests that abort a job: an unreachable worker must not make Abort wait."""
UPLOAD_ATTEMPTS = 3
_NOT_PROCESSED = (
    httpx2.ConnectError,
    httpx2.ConnectTimeout,
    httpx2.WriteError,
    httpx2.WriteTimeout,
)
"""Network errors before the worker can have received the whole upload. After any other (no answer
for 600 s, a reset while waiting) the worker may already run the job, and a second upload would
run it twice."""
_JOB_ID = re.compile(r"[\w-]+")
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RemoteTiming:
    """How often a remote job asks the worker, and how long it waits for it."""

    status_every_s: float = 1.0
    outage_limit_s: float = 120.0
    """How long the worker may be unreachable during a job before the job is failed."""
    retry_delay_s: float = 2.0
    """Between upload attempts that failed before the worker could have the whole upload."""


class RemoteError(UserError):
    pass


class _UnreachableError(Exception):
    """The worker cannot answer right now: a network error, or a 5xx from it or a proxy."""


class _AbortedError(Exception):
    """Abort came while a request was in flight."""


_BODY_LIMIT = 200


def _detail(response: httpx2.Response) -> str:
    """Return what the answer says, short: the worker's `detail` text, else the body's start."""
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    text = detail if isinstance(detail, str) else response.text
    text = " ".join(text.split())
    return text if len(text) <= _BODY_LIMIT else f"{text[:_BODY_LIMIT]}..."


def _check(response: httpx2.Response, action: str, hint: str = "") -> httpx2.Response:
    if response.status_code == httpx2.codes.UNAUTHORIZED:
        msg = "The remote worker rejected the token. Check the token in the settings."
        raise RemoteError(msg)
    if response.is_error:
        msg = (
            f"The remote worker could not {action}: HTTP {response.status_code} "
            f"{_detail(response)} {hint}"
        )
        raise RemoteError(msg.strip())
    return response


def _version_numbers(version: str) -> tuple[int, ...] | None:
    parts = version.split(".")
    return tuple(int(p) for p in parts) if all(p.isdigit() for p in parts) else None


def update_hint(worker_version: str, app_version: str = __version__) -> str:
    """Which side to update when worker and app disagree; empty if they run the same version."""
    if worker_version == app_version:
        return ""
    worker, app = _version_numbers(worker_version), _version_numbers(app_version)
    if not worker_version or (worker and app and worker < app):
        shown = worker_version or "an older version"
        return f"The worker runs PyScribe {shown}, this app {app_version}: update the worker."
    if worker and app and worker > app:
        return (
            f"The worker runs PyScribe {worker_version}, this app {app_version}: update this app."
        )
    return (
        f"The worker runs PyScribe {worker_version}, this app {app_version}: "
        "update the older of the two."
    )


class _AbortableFile(io.BufferedReader):
    """A track file whose reading stops with an error once the job is aborted.

    Without this an aborted upload would run on to its end, with the track files held open.
    """

    def __init__(self, path: Path, cancel: CancelSignal) -> None:
        super().__init__(io.FileIO(path))
        self._cancel = cancel

    def read(self, size: int | None = -1, /) -> bytes:
        if self._cancel.is_set():
            msg = "The upload was aborted."
            raise RemoteError(msg)
        return super().read(size)


@dataclass
class _Transfer:
    """One upload: what is sent where, and what the worker said about its version meanwhile."""

    client: httpx2.Client
    run_dir: Path
    info: RunInfo
    manifest: Manifest
    cancel: CancelSignal
    hint: str = ""
    """Which side to update, once the worker has answered the question before the upload."""


@contextmanager
def _timeout(client: httpx2.Client, timeout: httpx2.Timeout) -> Iterator[None]:
    """Use another timeout for what the client sends inside the block (its user is one thread)."""
    normal, client.timeout = client.timeout, timeout
    try:
        yield
    finally:
        client.timeout = normal


def check_worker_url(url: str) -> None:
    if not url.startswith(("http://", "https://")):
        msg = f"Remote worker URL must start with http:// or https://, got {url!r}."
        raise ValueError(msg)


class RemoteRunner:
    def __init__(
        self,
        url: str,
        token: str,
        client: Callable[[], httpx2.Client] | None = None,
        timing: RemoteTiming = RemoteTiming(),
    ) -> None:
        check_worker_url(url)
        self._url = url.rstrip("/") + API
        self._token = token
        self._timing = timing
        logging.getLogger("httpx2").setLevel(logging.WARNING)  # it logs every request at INFO
        self._client = client or (lambda: httpx2.Client(timeout=TIMEOUT))

    @property
    def name(self) -> str:
        return "remote"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> "RemoteJob":
        manifest = Manifest(
            options=options,
            tracks=tuple(t.file for t in info.tracks),
        )
        if cancel.is_set():
            msg = "The upload was aborted."
            raise RemoteError(msg)
        client = self._open_client()
        transfer = _Transfer(client, run_dir, info, manifest, cancel)
        upload = _Upload(
            lambda: self._upload(transfer),
            lambda outcome: self._abandon(client, outcome),
        )
        try:
            with cancel.on_set(upload.done.set):
                created = upload.result()
        except httpx2.HTTPError as error:
            client.close()
            msg = f"Cannot reach the remote worker at {self._url}: {error}"
            raise RemoteError(msg) from error
        except ValidationError as error:
            client.close()
            msg = f"The server at {self._url} is not a PyScribe worker. {transfer.hint}"
            raise RemoteError(msg.strip()) from error
        except BaseException:
            client.close()
            raise
        if created is None:
            msg = "The upload was aborted."
            raise RemoteError(msg)
        job_url = f"{self._url}/jobs/{created.id}"
        return RemoteJob(client, job_url, cancel, transfer.hint, self._timing)

    def release(self, reference: str) -> bool:
        """Delete a job of this worker that an earlier PyScribe left there; False if it is not one.

        Only this worker's own job addresses are followed: the token never goes anywhere else,
        whatever a stored file says.
        """
        prefix = f"{self._url}/jobs/"
        if not (reference.startswith(prefix) and _JOB_ID.fullmatch(reference[len(prefix) :])):
            return False
        client = self._open_client()
        try:
            with _timeout(client, CANCEL_TIMEOUT):
                response = client.delete(reference)
        finally:
            client.close()
        if response.status_code != httpx2.codes.NOT_FOUND:
            _check(response, "delete the old job")
        return True

    def _open_client(self) -> httpx2.Client:
        if not (self._token.isascii() and self._token.isprintable()):
            msg = (
                "The worker token contains line breaks, control or non-ASCII characters; "
                "paste the token again in the settings."
            )
            raise RemoteError(msg)
        client = self._client()
        client.headers["Authorization"] = f"Bearer {self._token}"
        return client

    def _upload(self, transfer: _Transfer) -> Created:
        self._preflight(transfer)
        for _ in range(UPLOAD_ATTEMPTS - 1):
            try:
                return self._post_job(transfer)
            except _NOT_PROCESSED as error:
                if transfer.cancel.is_set():
                    raise
                logger.warning("Upload to %s failed (%s); trying again", self._url, error)
                transfer.cancel.wait(self._timing.retry_delay_s)
        return self._post_job(transfer)

    def _preflight(self, transfer: _Transfer) -> None:
        """Ask the worker about itself before the (possibly huge) upload.

        Only a worker that says it has no Hugging Face token stops the job here; whatever else
        goes wrong with the question is reported by the upload itself.
        """
        try:
            answer = transfer.client.get(f"{self._url}/health").content
            health = Health.model_validate_json(answer)
        except (httpx2.HTTPError, ValidationError):
            return
        transfer.hint = update_hint(health.version)
        if transfer.manifest.options.diarize and health.hf_token is False:
            msg = (
                "The remote worker has no Hugging Face token, which speaker separation needs. "
                "On the worker, accept the speaker model's terms and log in with `hf auth login` "
                "(or set HF_TOKEN), or turn off speaker separation here."
            )
            raise RemoteError(msg)

    def _post_job(self, transfer: _Transfer) -> Created:
        with ExitStack() as files:
            parts = [
                (
                    "files",
                    (
                        t.file,
                        files.enter_context(
                            _AbortableFile(transfer.run_dir / t.file, transfer.cancel)
                        ),
                    ),
                )
                for t in transfer.info.tracks
            ]
            with _timeout(transfer.client, UPLOAD_TIMEOUT):
                response = transfer.client.post(
                    f"{self._url}/jobs",
                    data={"manifest": transfer.manifest.model_dump_json()},
                    files=parts,
                )
        return Created.model_validate_json(
            _check(response, "accept the job", transfer.hint).content
        )

    def _abandon(self, client: httpx2.Client, outcome: Created | Exception) -> None:
        """Clean up after an upload that ended after Abort: nobody will ever follow its job."""
        try:
            if isinstance(outcome, Created):
                self.release(f"{self._url}/jobs/{outcome.id}")
        except Exception:
            logger.warning("Could not delete the aborted job on the worker", exc_info=True)
        finally:
            client.close()


class _Upload:
    """The upload on a thread of its own, so that Abort need not wait for the network."""

    def __init__(
        self,
        send: Callable[[], Created],
        abandon: Callable[[Created | Exception], None],
    ) -> None:
        self._send = send
        self._abandon = abandon
        self._lock = threading.Lock()
        self._outcome: Created | Exception | None = None
        self._abandoned = False
        self.done = threading.Event()
        """Set when the upload ended, and by Abort."""
        threading.Thread(target=self._run, name="remote-upload", daemon=True).start()

    def result(self) -> Created | None:
        """Wait for the created job; None if Abort came first (the upload cleans up on its own)."""
        self.done.wait()
        with self._lock:
            outcome = self._outcome
            if outcome is None:
                self._abandoned = True
                return None
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _run(self) -> None:
        outcome: Created | Exception
        try:
            outcome = self._send()
        except Exception as error:
            logger.info("The upload ended with an error", exc_info=True)
            outcome = error
        with self._lock:
            self._outcome = outcome
            abandoned = self._abandoned
        self.done.set()
        if abandoned:
            self._abandon(outcome)


class RemoteJob:
    def __init__(
        self,
        client: httpx2.Client,
        url: str,
        cancel: CancelSignal | None = None,
        update_hint: str = "",
        timing: RemoteTiming = RemoteTiming(),
    ) -> None:
        self._client = client
        self._url = url
        self._timing = timing
        self._cancel = cancel or CancelSignal()
        """Abort ends a status request that is still waiting for the worker."""
        self._update_hint = update_hint
        self._finished = False
        self._delivered = False
        self._deleted = False
        self._last_check: float | None = None
        self._unreachable_since: float | None = None
        self._wait = threading.Event()

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def reference(self) -> str | None:
        """The job's address on the worker until the job was deleted there."""
        return None if self._deleted else self._url

    def poll(self, timeout: float) -> EngineEvent | None:
        if self._finished or self._delivered:
            return None
        self._wait.wait(timeout)
        asked = self._last_check
        if asked is not None and monotonic() - asked < self._timing.status_every_s:
            return None
        self._last_check = monotonic()
        try:
            status = self._status()
            event = self._event(status)
        except _UnreachableError as error:
            return self._outage(error)
        except _AbortedError:
            return None  # the job thread sees the signal on its next turn
        self._unreachable_since = None
        if isinstance(event, Done):
            self._delivered = True  # deleted on the worker only once the app has saved it
        elif isinstance(event, Failed):
            self._close(delete=True)
        return event

    def acknowledge(self) -> None:
        """Delete the job on the worker, now that the app has saved its transcript."""
        if self._delivered and not self._finished:
            self._close(delete=True)

    def cancel(self) -> None:
        if self._finished:
            return
        if self._delivered:
            self._close(delete=False)  # the transcript stays on the worker, for the day it keeps it
            return
        try:
            with _timeout(self._client, CANCEL_TIMEOUT):
                _check(self._client.post(f"{self._url}/cancel"), "cancel the job")
        except (httpx2.HTTPError, RemoteError):
            logger.exception("Cancelling the remote job %s failed", self._url)
            self._close(delete=False)  # a worker that does not answer will not delete either
        else:
            self._close(delete=True, timeout=CANCEL_TIMEOUT)

    def _status(self) -> JobStatus:
        try:
            return JobStatus.model_validate_json(self._get(self._url, "report").content)
        except ValidationError as error:
            msg = "The remote worker answered in a way this PyScribe does not understand."
            raise RemoteError(f"{msg} {self._update_hint}".strip()) from error

    def _event(self, status: JobStatus) -> EngineEvent:
        match status.state:
            case JobState.QUEUED:
                return Progress("Waiting on the remote worker", 0.0)
            case JobState.RUNNING:
                return Progress(f"{status.stage} (remote)", status.progress)
            case JobState.DONE:
                body = self._get(f"{self._url}/transcript", "send the transcript")
                return Done(Transcript.model_validate_json(body.content))
            case JobState.FAILED:
                return Failed(f"Remote worker: {status.error}")
            case _:
                # Fails type checking once JobState gains a state not handled above.
                assert_type(status.state, Literal[JobState.CANCELLED])
                return Failed("The job was cancelled on the remote worker.")

    def _get(self, url: str, action: str) -> httpx2.Response:
        try:
            response = self._get_unless_aborted(url)
        except httpx2.HTTPError as error:
            raise _UnreachableError(str(error)) from error
        if response.is_server_error:
            msg = f"HTTP {response.status_code}"
            raise _UnreachableError(msg)
        if response.status_code == httpx2.codes.NOT_FOUND:
            msg = (
                "The remote worker no longer knows this job (it was restarted or cleaned up). "
                "Transcribe again."
            )
            raise RemoteError(msg)
        return _check(response, action)

    def _get_unless_aborted(self, url: str) -> httpx2.Response:
        """GET on a thread of its own, so that Abort need not wait for a slow worker.

        The request that is cut off ends when the client is closed.
        """
        outcome: queue.Queue[httpx2.Response | Exception | None] = queue.Queue()

        def get() -> None:
            try:
                outcome.put(self._client.get(url))
            except Exception as error:
                logger.info("The status request ended with an error", exc_info=True)
                outcome.put(error)

        threading.Thread(target=get, name="remote-poll", daemon=True).start()
        with self._cancel.on_set(lambda: outcome.put(None)):
            first = outcome.get()
        if first is None:
            raise _AbortedError
        if isinstance(first, Exception):
            raise first
        return first

    def _outage(self, error: _UnreachableError) -> EngineEvent | None:
        now = monotonic()
        if self._unreachable_since is None:
            self._unreachable_since = now
        limit = self._timing.outage_limit_s
        if now - self._unreachable_since < limit:
            logger.warning("Remote worker unreachable, will retry: %s", error)
            return None
        self._close(delete=False)
        return Failed(f"Lost the remote worker for {limit:.0f} s: {error}")

    def _close(self, *, delete: bool, timeout: httpx2.Timeout = TIMEOUT) -> None:
        self._finished = True
        if delete:
            try:
                with _timeout(self._client, timeout):
                    response = self._client.delete(self._url)
            except httpx2.HTTPError:
                logger.exception("Could not delete the finished job %s on the worker", self._url)
            else:
                self._deleted = (
                    response.is_success or response.status_code == httpx2.codes.NOT_FOUND
                )
        self._client.close()
