import logging
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Literal, assert_type

import httpx2
from pydantic import BaseModel, ValidationError

from pyscribe.domain.errors import UserError
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.transcript import Transcript
from pyscribe.engine.api import Done, EngineEvent, Failed, Progress
from pyscribe.jobs.runners import CancelSignal
from pyscribe.jobs.transport import (
    CANCEL_TIMEOUT,
    TIMEOUT,
    AbortedError,
    UnreachableError,
    detail,
    get_unless_aborted,
    use_timeout,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RemoteTiming:
    status_every_s: float = 1.0
    outage_limit_s: float = 120.0
    retry_delay_s: float = 2.0
    """Between upload attempts that failed before the worker could have the whole upload."""
    clock: Callable[[], float] = monotonic


DEFAULT_TIMING = RemoteTiming()


class RemoteError(UserError):
    pass


class JobGoneError(RemoteError):
    """The worker no longer has the job: there is nothing left to ask it for, or to delete."""


def checked(response: httpx2.Response, action: str, hint: str = "") -> httpx2.Response:
    if response.status_code == httpx2.codes.UNAUTHORIZED:
        msg = "The remote worker rejected the token. Check the token in the settings."
        raise RemoteError(msg)
    if response.is_error:
        msg = (
            f"The remote worker could not {action}: HTTP {response.status_code} "
            f"{detail(response)} {hint}"
        )
        raise RemoteError(msg.strip())
    return response


class _JobReader:
    # A failed request is either an outage the job may wait out (`UnreachableError`) or an answer
    # the user has to act on (`RemoteError`).

    def __init__(
        self, client: httpx2.Client, url: str, cancel: CancelSignal, update_hint: str
    ) -> None:
        self._client = client
        self._url = url
        self._cancel = cancel
        """Abort ends a status request that is still waiting for the worker."""
        self._update_hint = update_hint

    def status(self) -> JobStatus:
        return self._understood(JobStatus, self._get(self._url, "report").content)

    def _understood[T: BaseModel](self, kind: type[T], answer: bytes) -> T:
        try:
            return kind.model_validate_json(answer)
        except ValidationError as error:
            msg = "The remote worker answered in a way this PyScribe does not understand."
            raise RemoteError(f"{msg} {self._update_hint}".strip()) from error

    def event(self, status: JobStatus) -> EngineEvent:
        match status.state:
            case JobState.QUEUED:
                return Progress("Waiting on the remote worker", 0.0)
            case JobState.RUNNING:
                return Progress(f"{status.stage} (remote)", status.progress, status.stage_progress)
            case JobState.DONE:
                body = self._get(f"{self._url}/transcript", "send the transcript")
                return Done(self._understood(Transcript, body.content))
            case JobState.FAILED:
                return Failed(f"Remote worker: {status.error}")
            case _:
                # Fails type checking once JobState gains a state not handled above.
                assert_type(status.state, Literal[JobState.CANCELLED])
                return Failed("The job was cancelled on the remote worker.")

    def _get(self, url: str, action: str) -> httpx2.Response:
        try:
            response = get_unless_aborted(self._client, url, self._cancel)
        except httpx2.HTTPError as error:
            raise UnreachableError(str(error)) from error
        if response.is_server_error:
            msg = f"HTTP {response.status_code}"
            raise UnreachableError(msg)
        if response.status_code == httpx2.codes.NOT_FOUND:
            msg = (
                "The remote worker no longer knows this job (it was restarted or cleaned up). "
                "Transcribe again."
            )
            raise JobGoneError(msg)
        return checked(response, action)


class RemoteJob:
    def __init__(
        self,
        client: httpx2.Client,
        url: str,
        cancel: CancelSignal | None = None,
        update_hint: str = "",
        timing: RemoteTiming = DEFAULT_TIMING,
    ) -> None:
        self._client = client
        self._url = url
        self._timing = timing
        self._cancel = cancel or CancelSignal()
        self._reader = _JobReader(client, url, self._cancel, update_hint)
        self._finished = False
        self._delivered = False
        self._deleted = False
        self._last_check: float | None = None
        self._unreachable_since: float | None = None

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def reference(self) -> str | None:
        return None if self._deleted else self._url

    def poll(self, timeout: float) -> EngineEvent | None:
        # An abort ends the wait: the job loop then cancels the job.
        if self._finished or self._delivered or self._cancel.wait(timeout) or not self._due():
            return None
        try:
            status = self._reader.status()
            event = self._reader.event(status)
        except UnreachableError as error:
            return self._outage(error)
        except AbortedError:
            return None  # the job thread sees the signal on its next turn
        except RemoteError as error:
            # The job, perhaps with its transcript, stays on the worker: once the token or this
            # app is fixed, the next start fetches it. Only a job the worker lost is forgotten.
            self._close(delete=False)
            self._deleted = isinstance(error, JobGoneError)
            return Failed(str(error))
        self._unreachable_since = None
        if isinstance(event, Done):
            self._delivered = True  # deleted on the worker only once the app has saved it
        elif isinstance(event, Failed):
            self._close(delete=True)
        return event

    def _due(self) -> bool:
        now = self._timing.clock()
        if self._last_check is not None and now - self._last_check < self._timing.status_every_s:
            return False
        self._last_check = now
        return True

    def acknowledge(self) -> None:
        if self._delivered and not self._finished:
            self._close(delete=True)

    def cancel(self) -> None:
        if self._finished:
            return
        if self._delivered:
            self._close(delete=False)  # the transcript stays on the worker, for the day it keeps it
            return
        try:
            with use_timeout(self._client, CANCEL_TIMEOUT):
                checked(self._client.post(f"{self._url}/cancel"), "cancel the job")
        except (httpx2.HTTPError, RemoteError) as error:
            logger.warning("Cancelling the remote job %s failed: %s", self._url, error)
            self._close(delete=False)  # a worker that does not answer will not delete either
        else:
            self._close(delete=True, timeout=CANCEL_TIMEOUT)

    def _outage(self, error: UnreachableError) -> EngineEvent | None:
        now = self._timing.clock()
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
                with use_timeout(self._client, timeout):
                    response = self._client.delete(self._url)
            except httpx2.HTTPError as error:
                logger.warning(
                    "Could not delete the finished job %s on the worker: %s", self._url, error
                )
            else:
                self._deleted = (
                    response.is_success or response.status_code == httpx2.codes.NOT_FOUND
                )
        self._client.close()
