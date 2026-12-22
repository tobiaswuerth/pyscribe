import io
import logging
import re
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import override

import httpx2
from pydantic import ValidationError

from pyscribe.arguments import MAX_PORT
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.compatibility import update_hint
from pyscribe.jobs.protocol import (
    API,
    DEFAULT_PORT,
    Created,
    Health,
    Manifest,
    fits_a_header,
)
from pyscribe.jobs.remote_job import (
    DEFAULT_TIMING,
    RemoteError,
    RemoteJob,
    RemoteTiming,
    checked,
)
from pyscribe.jobs.runners import CancelSignal
from pyscribe.jobs.transport import (
    CANCEL_TIMEOUT,
    TIMEOUT,
    UPLOAD_TIMEOUT,
    use_timeout,
)
from pyscribe.jobs.upload import NOT_PROCESSED, UPLOAD_ATTEMPTS, Transfer, Upload

_JOB_ID = re.compile(r"[\w-]{1,64}")
RESUME_OUTAGE_S = 10.0
"""A job followed again after a restart is not waited for long: the next start asks again."""
logger = logging.getLogger(__name__)


class _AbortableFile(io.BufferedReader):
    """Without this an aborted upload would run on to its end, with the track files held open."""

    def __init__(self, path: Path, cancel: CancelSignal) -> None:
        super().__init__(io.FileIO(path))
        self._cancel = cancel

    @override
    def read(self, size: int | None = -1, /) -> bytes:
        if self._cancel.is_set():
            msg = "The upload was aborted."
            raise RemoteError(msg)
        return super().read(size)


def check_worker_url(url: str) -> None:
    if not url.startswith(("http://", "https://")):
        msg = f"Remote worker URL must start with http:// or https://, got {url!r}."
        raise ValueError(msg)
    if not _names_a_server(url):
        msg = (
            "Enter the remote worker's URL as its address and port alone, "
            f"like http://gpu-box:{DEFAULT_PORT}."
        )
        raise ValueError(msg)


def _names_a_server(url: str) -> bool:
    try:
        address = httpx2.URL(url)
    except httpx2.InvalidURL:
        return False
    port_exists = address.port is None or 1 <= address.port <= MAX_PORT
    alone = not address.userinfo and not {"?", "#"} & set(url)
    return _can_be_looked_up(address.host) and port_exists and alone


def _can_be_looked_up(host: str) -> bool:
    try:
        return bool(host.encode("idna"))
    except UnicodeError:
        return False


class RemoteRunner:
    def __init__(
        self,
        url: str,
        token: str,
        client: Callable[[], httpx2.Client] | None = None,
        timing: RemoteTiming = DEFAULT_TIMING,
    ) -> None:
        check_worker_url(url)
        self._url = url.rstrip("/") + API
        self._token = token
        self._timing = timing
        self._client = client or (lambda: httpx2.Client(timeout=TIMEOUT))

    @property
    def name(self) -> str:
        return "remote"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RemoteJob:
        manifest = Manifest(
            options=options,
            tracks=tuple(t.file for t in info.tracks),
            cuts=info.cuts,
        )
        if cancel.is_set():
            msg = "The upload was aborted."
            raise RemoteError(msg)
        client = self._open_client()
        transfer = Transfer(client, run_dir, info, manifest, cancel)
        upload = Upload(
            lambda: self._upload(transfer),
            lambda outcome: self._abandon(client, outcome),
        )
        try:
            with cancel.on_set(upload.done.set):
                created = upload.created()
        except httpx2.HTTPError as error:
            client.close()
            raise self._unreachable(error) from error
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

    def owns(self, reference: str) -> bool:
        # Only this worker's own job addresses are followed: the token never goes anywhere else,
        # whatever a stored file says.
        prefix = f"{self._url}/jobs/"
        return reference.startswith(prefix) and bool(_JOB_ID.fullmatch(reference[len(prefix) :]))

    def resume(self, reference: str, cancel: CancelSignal) -> RemoteJob:
        timing = replace(self._timing, outage_limit_s=RESUME_OUTAGE_S)
        return RemoteJob(self._open_client(), reference, cancel, timing=timing)

    def release(self, reference: str) -> bool:
        if not self.owns(reference):
            return False
        client = self._open_client()
        try:
            with use_timeout(client, CANCEL_TIMEOUT):
                response = client.delete(reference)
        except httpx2.HTTPError as error:
            raise self._unreachable(error) from error
        finally:
            client.close()
        if response.status_code != httpx2.codes.NOT_FOUND:
            checked(response, "delete the old job")
        return True

    def _unreachable(self, error: httpx2.HTTPError) -> RemoteError:
        return RemoteError(f"Cannot reach the remote worker at {self._url}: {error}")

    def _open_client(self) -> httpx2.Client:
        if not fits_a_header(self._token):
            msg = (
                "The worker token contains line breaks, control or non-ASCII characters; "
                "paste the token again in the settings."
            )
            raise RemoteError(msg)
        try:
            client = self._client()
        except OSError as error:
            msg = (
                f"The certificates for the connection to the worker cannot be read ({error}). If "
                "SSL_CERT_FILE or SSL_CERT_DIR is set, correct or remove it, then start PyScribe "
                "again."
            )
            raise RemoteError(msg) from error
        client.headers["Authorization"] = f"Bearer {self._token}"
        return client

    def _upload(self, transfer: Transfer) -> Created:
        _preflight(self._url, transfer)
        for _ in range(UPLOAD_ATTEMPTS - 1):
            try:
                return _post_job(self._url, transfer)
            except NOT_PROCESSED as error:
                if transfer.cancel.is_set():
                    raise
                logger.warning("Upload to %s failed (%s); trying again", self._url, error)
                transfer.cancel.wait(self._timing.retry_delay_s)
        return _post_job(self._url, transfer)

    def _abandon(self, client: httpx2.Client, outcome: Created | Exception) -> None:
        """Clean up after an upload that ended after Abort: nobody will ever follow its job."""
        try:
            if isinstance(outcome, Created):
                self.release(f"{self._url}/jobs/{outcome.id}")
        except RemoteError as error:
            logger.warning("Could not delete the aborted job on the worker: %s", error)
        finally:
            client.close()


def _preflight(url: str, transfer: Transfer) -> None:
    """Before the (possibly huge) upload.

    Only a worker that says it has no Hugging Face token stops the job here; whatever else
    goes wrong with the question is reported by the upload itself.
    """
    try:
        answer = transfer.client.get(f"{url}/health").content
        health = Health.model_validate_json(answer)
    except (httpx2.HTTPError, ValidationError):
        return
    transfer.hint = update_hint(health.version)
    if transfer.manifest.options.diarize and health.hf_token is False:
        msg = (
            "The remote worker has no Hugging Face token, which speaker separation needs. "
            "On the worker, accept the speaker model's terms and log in with "
            "`uvx --from huggingface_hub hf auth login` (or set HF_TOKEN), or turn off speaker "
            "separation here."
        )
        raise RemoteError(msg)


def _post_job(url: str, transfer: Transfer) -> Created:
    with ExitStack() as files:
        parts = [
            (
                "files",
                (
                    t.file,
                    files.enter_context(_AbortableFile(transfer.run_dir / t.file, transfer.cancel)),
                ),
            )
            for t in transfer.info.tracks
        ]
        with use_timeout(transfer.client, UPLOAD_TIMEOUT):
            response = transfer.client.post(
                f"{url}/jobs",
                data={"manifest": transfer.manifest.model_dump_json()},
                files=parts,
            )
    return Created.model_validate_json(checked(response, "accept the job", transfer.hint).content)
