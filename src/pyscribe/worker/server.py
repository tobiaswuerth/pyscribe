import argparse
import hmac
import logging
import os
import shutil
import socket
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Annotated, Protocol

import platformdirs
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from pyscribe import __version__
from pyscribe.arguments import port_number
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.domain.transcript import Transcript
from pyscribe.engine.hub import stored_token
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import (
    API,
    AUTH_ENV_VAR,
    DEFAULT_PORT,
    Created,
    Health,
    Manifest,
    fits_a_header,
)
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.instance import AlreadyRunningError, hold_lock
from pyscribe.storage.runs import RunStore, RunStoreError

RETENTION = timedelta(days=1)
CANCEL_WAIT_S = 15.0
MIN_TOKEN_LENGTH = 16
GENERATE_COMMAND = 'python -c "import secrets; print(secrets.token_urlsafe(32))"'
RESTARTED = "The remote worker was restarted before this job finished. Start it again."
_COPY_CHUNK = 1024 * 1024
logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Outside:
    now: Callable[[], datetime] = utc_now
    runner: Callable[[EngineHost], Runner] = LocalRunner
    engine: Callable[[], EngineHost] = EngineHost
    stored_token: Callable[[], str | None] = stored_token


class Serve(Protocol):
    def __call__(self, app: FastAPI, /, *, host: str, port: int) -> None: ...


class Listen(Protocol):
    def __call__(
        self, address: tuple[str, int], /, *, family: socket.AddressFamily
    ) -> socket.socket: ...


class _Cleanup:
    def __init__(self, store: RunStore, manager: JobManager, now: Callable[[], datetime]) -> None:
        self.store = store
        self.manager = manager
        self.now = now
        self._removing = threading.Lock()

    def remove(self, run_id: str) -> bool:
        # False if a concurrent call already did.
        self.manager.cancel(run_id)
        # The engine process holds the track files open until it has been stopped.
        if not self.manager.watch.wait_finished(run_id, timeout=CANCEL_WAIT_S):
            raise HTTPException(status.HTTP_409_CONFLICT, "The job is still stopping; retry.")
        with self._removing:
            if not self.store.folders.run_dir(run_id).exists():
                self.manager.forget(run_id)  # its files are gone: so is the job
                return False
            self.store.folders.delete(run_id)
            self.manager.forget(run_id)  # only now: a folder that could not be deleted is retried
            return True

    def purge_old(self) -> None:
        now = self.now()
        known = self.manager.watch.statuses()
        for run_id, current in known.items():
            if current.state in FINISHED:
                self._purge(run_id, partial(self._remove_if_done_long_ago, run_id, current, now))
        for run_id in self.store.folders.ids():
            if run_id not in known:
                self._purge(run_id, partial(self._remove_if_old, run_id, now))

    def _remove_if_done_long_ago(self, run_id: str, current: JobStatus, now: datetime) -> None:
        done_at = current.finished_at
        if done_at is None or done_at > now:  # unreadable, or from a clock that was ahead
            done_at = self.store.folders.modified_at(run_id)
        if now - done_at > RETENTION:
            self.remove(run_id)

    def _remove_if_old(self, run_id: str, now: datetime) -> None:
        # A folder that no job owns is an upload killed before it was queued.
        if now - self.store.folders.modified_at(run_id) > RETENTION:
            self.store.folders.delete(run_id)

    def _purge(self, run_id: str, remove: Callable[[], object]) -> None:
        try:
            remove()
        except (OSError, RunStoreError):
            logger.warning("Cannot purge the folder %s yet; will retry", run_id, exc_info=True)


class _Worker:
    def __init__(
        self,
        store: RunStore,
        manager: JobManager,
        now: Callable[[], datetime],
        runner: Callable[[], Runner],
        cleanup: _Cleanup,
    ) -> None:
        self.store = store
        self.manager = manager
        self.now = now
        self.runner = runner
        self.cleanup = cleanup

    def create(
        self, manifest: Annotated[str, Form()], files: Annotated[list[UploadFile], File()]
    ) -> Created:
        tracks, parsed = _parse_manifest(manifest)
        uploads = {f.filename or "": f for f in files}
        if sorted(uploads) != sorted(t.file for t in tracks):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Uploaded files must match manifest tracks."
            )
        self.cleanup.purge_old()
        created = self.now()
        run_id, path = self.store.folders.create(created)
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
                    cuts=parsed.cuts,
                )
            )
            self.manager.enqueue(run_id, parsed.options, self.runner())
        except BaseException:
            shutil.rmtree(path, ignore_errors=True)
            raise
        return Created(id=run_id)

    def status(self, run_id: str) -> JobStatus:
        current = self.manager.watch.status(run_id)
        if current is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No job {run_id}.")
        return current

    def cancel(self, run_id: str) -> None:
        self.status(run_id)
        self.manager.cancel(run_id)

    def transcript(self, run_id: str) -> Transcript:
        if self.status(run_id).state is not JobState.DONE:
            raise HTTPException(status.HTTP_409_CONFLICT, "The job has not finished.")
        try:
            result = self.store.load_transcript(run_id)
        except (UnicodeDecodeError, ValidationError):
            logger.warning("The transcript of %s cannot be read", run_id, exc_info=True)
            result = None
        if result is None:
            msg = "This job's transcript is missing or damaged on the worker; transcribe again."
            raise HTTPException(status.HTTP_410_GONE, msg)
        return result

    def delete(self, run_id: str) -> None:
        self.status(run_id)
        try:
            removed = self.cleanup.remove(run_id)
        except RunStoreError as error:
            detail = f"The job's files are in use on the worker; retry. ({error})"
            raise HTTPException(status.HTTP_409_CONFLICT, detail) from error
        if not removed:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No job {run_id}.")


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
    engine: EngineHost,
    outside: Outside = Outside(),
) -> FastAPI:
    check_token(token)
    cleanup = _Cleanup(store, manager, outside.now)
    cleanup.purge_old()
    runner = partial(outside.runner, engine)
    worker = _Worker(store, manager, outside.now, runner, cleanup)
    job = f"{API}/jobs/{{run_id}}"
    app = FastAPI(title="PyScribe worker", version="1")

    def health() -> Health:
        return Health(version=__version__, hf_token=bool(outside.stored_token()))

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
    app.add_api_route(f"{API}/health", health, methods=["GET"])
    app.add_api_route(f"{API}/jobs", worker.create, methods=["POST"], status_code=201)
    app.add_api_route(job, worker.status, methods=["GET"])
    app.add_api_route(f"{job}/cancel", worker.cancel, methods=["POST"], status_code=202)
    app.add_api_route(f"{job}/transcript", worker.transcript, methods=["GET"])
    app.add_api_route(job, worker.delete, methods=["DELETE"], status_code=204)
    return app


def check_token(token: str) -> None:
    if not token:
        msg = f"The worker needs a token; set {AUTH_ENV_VAR}. Make one with: {GENERATE_COMMAND}"
        raise ValueError(msg)
    if len(token) < MIN_TOKEN_LENGTH:
        msg = (
            f"The worker token must have at least {MIN_TOKEN_LENGTH} characters; a short one can "
            f"be guessed. Make one with: {GENERATE_COMMAND}"
        )
        raise ValueError(msg)
    if not fits_a_header(token):
        msg = (
            "The worker token contains line breaks, control or non-ASCII characters, which no app "
            f"can send. Make one with: {GENERATE_COMMAND}"
        )
        raise ValueError(msg)


def ensure_port_is_free(host: str, port: int, *, listen: Listen = socket.create_server) -> None:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        listen((host, port), family=family).close()
    except OSError as error:
        msg = f"Port {port} on {host} is not available ({error}). Choose another with --port."
        raise ValueError(msg) from error


def main(
    argv: list[str] | None = None,
    *,
    check_port: Callable[[str, int], None] = ensure_port_is_free,
    serve: Serve = uvicorn.run,
    outside: Outside = Outside(),
) -> None:
    default_data_dir = platformdirs.user_cache_path("PyScribe", appauthor=False) / "worker"
    parser = argparse.ArgumentParser(
        description=f"PyScribe transcription worker. The access token is read from {AUTH_ENV_VAR}."
    )
    parser.add_argument("--version", action="version", version=f"pyscribe-worker {__version__}")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Where to listen; 0.0.0.0 accepts computers on the network. Default: %(default)s.",
    )
    parser.add_argument(
        "--port", type=port_number, default=DEFAULT_PORT, help="Default: %(default)s."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir,
        help="Where uploaded jobs are kept while they run. Default: %(default)s.",
    )
    args = parser.parse_args(argv)
    token = os.environ.get(AUTH_ENV_VAR, "").strip()
    try:
        check_token(token)
        check_port(args.host, args.port)
    except ValueError as error:
        parser.error(str(error))
    logging.basicConfig(level=logging.INFO)
    already_running = (
        f"Another PyScribe worker already uses the data folder {args.data_dir}. Stop it first, "
        "or start this one with a different --data-dir."
    )
    try:
        lock = hold_lock(args.data_dir / "worker.lock", already_running=already_running)
    except (AlreadyRunningError, OSError) as error:
        parser.exit(1, f"{error}\n")
    with lock:
        _serve(args, token, serve, outside)


def _serve(args: argparse.Namespace, token: str, serve: Serve, outside: Outside) -> None:
    store = RunStore(args.data_dir)

    manager = JobManager(store, now=outside.now, restart_message=RESTARTED)
    manager.load_existing()
    manager.start()
    engine = outside.engine()
    try:
        app = create_app(store, manager, token, engine=engine, outside=outside)
        serve(app, host=args.host, port=args.port)
    finally:
        manager.shutdown()
        engine.close()
