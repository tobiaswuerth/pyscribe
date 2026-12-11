from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx2
from fakes import FakeClock

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.protocol import Created
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.remote_job import RemoteJob, RemoteTiming
from pyscribe.jobs.runners import CancelSignal

URL = "http://worker.example"
JOB_URL = f"{URL}/v1/jobs/run-1"
Handler = Callable[[httpx2.Request], httpx2.Response]
FAST = RemoteTiming(status_every_s=0.0, retry_delay_s=0.0, clock=FakeClock().now)
CREATED = httpx2.Response(201, content=Created(id="run-1").model_dump_json())


class Wire:
    # The question a runner asks about the worker before an upload is answered by `health` and kept
    # apart, so that the handler only sees the job's own requests.

    def __init__(self, handler: Handler, health: Handler | None = None) -> None:
        self.requests: list[httpx2.Request] = []
        self.health_requests: list[httpx2.Request] = []
        answer_health = health or (lambda _request: httpx2.Response(200, json={"status": "ok"}))

        def record(request: httpx2.Request) -> httpx2.Response:
            if request.url.path == "/v1/health":
                self.health_requests.append(request)
                return answer_health(request)
            self.requests.append(request)
            return handler(request)

        self.client = httpx2.Client(transport=httpx2.MockTransport(record))

    @property
    def sent(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.requests]


def status_answer(
    state: JobState,
    stage: str = "",
    progress: float = 0.0,
    error: str | None = None,
    stage_progress: float | None = None,
) -> httpx2.Response:
    status = JobStatus(
        state=state, stage=stage, progress=progress, error=error, stage_progress=stage_progress
    )
    return httpx2.Response(200, content=status.model_dump_json())


def unreachable(request: httpx2.Request) -> httpx2.Response:
    msg = "connection refused"
    raise httpx2.ConnectError(msg, request=request)


def timeouts(wire: Wire) -> list[dict[str, float | None]]:
    return [dict(r.extensions["timeout"]) for r in wire.requests]


def recorded_run(folder: Path) -> tuple[Path, RunInfo]:
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="m", sample_rate=1
    )
    (folder / track.file).write_bytes(b"audio")
    created = datetime(2026, 11, 26, 12, tzinfo=UTC)
    info = RunInfo(
        id="2026-11-26_12-00-00",
        created=created,
        duration_s=1,
        state=RecordingState.COMPLETE,
        tracks=(track,),
    )
    return folder, info


def start_job(
    wire: Wire,
    run: tuple[Path, RunInfo],
    cancel: CancelSignal | None = None,
    timing: RemoteTiming = FAST,
) -> RemoteJob:
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=timing)
    return runner.start(*run, TranscriptionOptions(), cancel or CancelSignal())
