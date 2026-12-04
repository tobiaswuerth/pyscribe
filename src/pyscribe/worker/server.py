"""The remote worker: `pyscribe-worker` on a machine with a GPU.

Uploaded jobs are stored as runs under the worker's data folder (owner: the worker; a job's folder
is deleted when the client deletes the job, and finished jobs older than a day are purged when the
next job arrives).
"""

import argparse
import hmac
import logging
import os
import shutil
import threading
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import platformdirs
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from pyscribe import __version__
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.domain.transcript import Transcript
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import API, AUTH_ENV_VAR, DEFAULT_PORT, Created, Manifest
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.runs import RunStore

RETENTION = timedelta(days=1)
CANCEL_WAIT_S = 15.0
_COPY_CHUNK = 1024 * 1024
logger = logging.getLogger(__name__)


class _Worker:
    def __init__(
        self,
        store: RunStore,
        manager: JobManager,
        now: Callable[[], datetime],
        runner: Callable[[], Runner],
    ) -> None:
        self.store = store
        self.manager = manager
        self.now = now
        self.runner = runner
        self._removing = threading.Lock()

    def health(self) -> dict[str, str]:
        return {"status": "ok"}

    def create(
        self, manifest: Annotated[str, Form()], files: Annotated[list[UploadFile], File()]
    ) -> Created:
        tracks, parsed = _parse_manifest(manifest)
        uploads = {f.filename or "": f for f in files}
        if sorted(uploads) != sorted(t.file for t in tracks):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Uploaded files must match manifest tracks."
            )
        self.purge_old()
        created = self.now()
        run_id, path = self.store.create_run_dir(created)
        try:
            for track in tracks:
                with (path / track.file).open("wb") as out:
                    shutil.copyfileobj(uploads[track.file].file, out, _COPY_CHUNK)
            self.store.save_info(
                RunInfo(
                    id=run_id,
                    created=created,
                    duration_s=0.0,
                    state=RecordingState.COMPLETE,
                    tracks=tracks,
                    source="import",
                )
            )
            self.manager.enqueue(run_id, parsed.options, self.runner())
        except BaseException:
            shutil.rmtree(path, ignore_errors=True)
            raise
        return Created(id=run_id)

    def status(self, run_id: str) -> JobStatus:
        current = self.manager.status(run_id)
        if current is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No job {run_id}.")
        return current

    def cancel(self, run_id: str) -> None:
        self.status(run_id)
        self.manager.cancel(run_id)

    def transcript(self, run_id: str) -> Transcript:
        if self.status(run_id).state is not JobState.DONE:
            raise HTTPException(status.HTTP_409_CONFLICT, "The job has not finished.")
        result = self.store.load_transcript(run_id)
        if result is None:
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Transcript file missing.")
        return result

    def delete(self, run_id: str) -> None:
        self.status(run_id)
        if not self.remove(run_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No job {run_id}.")

    def remove(self, run_id: str) -> bool:
        """Delete the job; False if a concurrent call already did."""
        self.manager.cancel(run_id)
        # The engine process holds the track files open until it has been stopped.
        if not self.manager.wait_finished(run_id, timeout=CANCEL_WAIT_S):
            raise HTTPException(status.HTTP_409_CONFLICT, "The job is still stopping; retry.")
        with self._removing:
            folder = self.store.run_dir(run_id)
            if not folder.exists():
                return False
            shutil.rmtree(folder)
            self.manager.forget(run_id)  # only now: a folder that could not be deleted is retried
            return True

    def purge_old(self) -> None:
        now = self.now()
        for run_id, current in self.manager.statuses().items():
            done_at = current.finished_at
            if current.state in FINISHED and done_at is not None and now - done_at > RETENTION:
                try:
                    self.remove(run_id)
                except OSError:
                    logger.warning("Cannot purge job %s yet; will retry", run_id, exc_info=True)


def _parse_manifest(manifest: str) -> tuple[tuple[TrackInfo, ...], Manifest]:
    try:
        parsed = Manifest.model_validate_json(manifest)
        labels = track_labels([TrackKind.FILE] * len(parsed.tracks))
        tracks = tuple(
            TrackInfo(file=file, label=label, kind=TrackKind.FILE, device_name="", sample_rate=0)
            for file, label in zip(parsed.tracks, labels, strict=True)
        )
    except ValidationError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
    return tracks, parsed


def create_app(
    store: RunStore,
    manager: JobManager,
    token: str,
    *,
    now: Callable[[], datetime],
    runner: Callable[[], Runner] = LocalRunner,
) -> FastAPI:
    if not token:
        msg = f"The worker needs a token; set {AUTH_ENV_VAR}."
        raise ValueError(msg)

    worker = _Worker(store, manager, now, runner)
    job = f"{API}/jobs/{{run_id}}"
    app = FastAPI(title="PyScribe worker", version="1")

    async def authorize(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Runs before routing parses (and spools) an upload body.
        if request.url.path != f"{API}/health":
            scheme, _, given = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                given.encode(), token.encode()
            ):
                return JSONResponse(
                    {"detail": "Missing or wrong worker token."}, status.HTTP_401_UNAUTHORIZED
                )
        return await call_next(request)

    app.middleware("http")(authorize)
    app.add_api_route(f"{API}/health", worker.health, methods=["GET"])
    app.add_api_route(f"{API}/jobs", worker.create, methods=["POST"], status_code=201)
    app.add_api_route(job, worker.status, methods=["GET"])
    app.add_api_route(f"{job}/cancel", worker.cancel, methods=["POST"], status_code=202)
    app.add_api_route(f"{job}/transcript", worker.transcript, methods=["GET"])
    app.add_api_route(job, worker.delete, methods=["DELETE"], status_code=204)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=f"PyScribe transcription worker. The access token is read from {AUTH_ENV_VAR}."
    )
    parser.add_argument("--version", action="version", version=f"pyscribe {__version__}")
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to accept LAN clients.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Default: %(default)s.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=platformdirs.user_cache_path("PyScribe", appauthor=False) / "worker",
    )
    args = parser.parse_args(argv)
    token = os.environ.get(AUTH_ENV_VAR, "")
    if not token:
        parser.error(f"Set the {AUTH_ENV_VAR} environment variable to the token clients will send.")
    logging.basicConfig(level=logging.INFO)
    store = RunStore(args.data_dir)

    def utc_now() -> datetime:
        return datetime.now(UTC)

    manager = JobManager(store, now=utc_now)
    manager.load_existing()
    manager.start()
    try:
        uvicorn.run(create_app(store, manager, token, now=utc_now), host=args.host, port=args.port)
    finally:
        manager.shutdown()
