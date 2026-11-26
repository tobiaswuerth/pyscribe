import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fakes import wait_until
from fastapi.testclient import TestClient

from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Failed
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteError, RemoteRunner
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.runs import RunStore
from pyscribe.worker.server import create_app

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
AUTH = "fixture-credential"


class Worker:
    def __init__(self, root: Path, target: str) -> None:
        self.store = RunStore(root)

        def runner() -> Runner:
            return LocalRunner(target)

        self.manager = JobManager(self.store, now=lambda: NOW)
        self.manager.start()
        self.app = create_app(self.store, self.manager, AUTH, now=lambda: NOW, runner=runner)

    def client(self) -> TestClient:
        return TestClient(self.app)


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[Worker]:
    w = Worker(tmp_path / "worker", "engine_targets:echo")
    yield w
    w.manager.shutdown()


@pytest.fixture
def local_run(tmp_path: Path) -> tuple[Path, RunInfo]:
    run_dir = tmp_path / "client-run"
    run_dir.mkdir()
    tracks = (
        TrackInfo(
            file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="m", sample_rate=1
        ),
        TrackInfo(
            file="02-system.flac",
            label="System",
            kind=TrackKind.OUTPUT,
            device_name="s",
            sample_rate=1,
        ),
    )
    for track in tracks:
        (run_dir / track.file).write_bytes(b"audio bytes for " + track.file.encode())
    info = RunInfo(
        id="2026-11-26_12-00-00",
        created=NOW,
        duration_s=1,
        state=RecordingState.COMPLETE,
        tracks=tracks,
    )
    return run_dir, info


def _remember(event: EngineEvent | None, into: list[EngineEvent]) -> bool:
    if event is not None:
        into.append(event)
    return False


def test_health_needs_no_token(worker: Worker) -> None:
    assert worker.client().get("/v1/health").json() == {"status": "ok"}


def test_requests_without_the_token_are_rejected(worker: Worker) -> None:
    client = worker.client()

    assert client.get("/v1/jobs/2026-11-26_12-00-00").status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.get("/v1/jobs/2026-11-26_12-00-00", headers=wrong).status_code == 401


def test_remote_round_trip(worker: Worker, local_run: tuple[Path, RunInfo]) -> None:
    run_dir, info = local_run
    runner = RemoteRunner("http://testserver", AUTH, client=worker.client)

    job = runner.start(run_dir, info, TranscriptionOptions())
    seen: list[EngineEvent] = []
    wait_until(lambda: job.finished or bool(_remember(job.poll(0.05), seen)), 60)

    assert isinstance(seen[-1], Done)
    texts = [u.text for u in seen[-1].transcript.utterances]
    assert texts[0].startswith("Hallo aus")
    assert texts[0].endswith("01-mic.flac")
    assert list(worker.store.root.iterdir()) == []  # the client deleted the finished job


def test_wrong_token_is_explained(worker: Worker, local_run: tuple[Path, RunInfo]) -> None:
    run_dir, info = local_run
    runner = RemoteRunner("http://testserver", "wrong", client=worker.client)

    with pytest.raises(RemoteError, match="rejected the token"):
        runner.start(run_dir, info, TranscriptionOptions())


def test_manifest_and_files_must_match(worker: Worker) -> None:
    client = worker.client()
    manifest = {"options": {}, "tracks": [{"file": "a.flac", "label": "Mic"}]}

    response = client.post(
        "/v1/jobs",
        headers={"Authorization": f"Bearer {AUTH}"},
        data={"manifest": json.dumps(manifest)},
        files=[("files", ("b.flac", b"x"))],
    )

    assert response.status_code == 422


def test_path_traversal_in_manifest_is_rejected(worker: Worker) -> None:
    manifest = {"options": {}, "tracks": [{"file": "../evil.flac", "label": "Mic"}]}

    response = worker.client().post(
        "/v1/jobs",
        headers={"Authorization": f"Bearer {AUTH}"},
        data={"manifest": json.dumps(manifest)},
        files=[("files", ("../evil.flac", b"x"))],
    )

    assert response.status_code == 422
    assert not (worker.store.root.parent / "evil.flac").exists()


def test_remote_failure_is_reported(tmp_path: Path, local_run: tuple[Path, RunInfo]) -> None:
    w = Worker(tmp_path / "w", "engine_targets:boom")
    try:
        run_dir, info = local_run
        job = RemoteRunner("http://testserver", AUTH, client=w.client).start(
            run_dir, info, TranscriptionOptions()
        )
        seen: list[EngineEvent] = []
        wait_until(lambda: job.finished or bool(_remember(job.poll(0.05), seen)), 60)
    finally:
        w.manager.shutdown()

    assert seen[-1] == Failed("Remote worker: RuntimeError: Grafikkarte überhitzt")


def test_remote_cancel_stops_and_removes_the_job(
    tmp_path: Path, local_run: tuple[Path, RunInfo]
) -> None:
    w = Worker(tmp_path / "w", "engine_targets:hang")
    try:
        run_dir, info = local_run
        job = RemoteRunner("http://testserver", AUTH, client=w.client).start(
            run_dir, info, TranscriptionOptions()
        )
        wait_until(
            lambda: any(s.state is JobState.RUNNING for s in w.manager.statuses().values()), 60
        )
        job.cancel()
    finally:
        w.manager.shutdown()

    assert job.finished
    assert list(w.store.root.iterdir()) == []


def test_invalid_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="http"):
        RemoteRunner("gpu-box:8765", AUTH)
