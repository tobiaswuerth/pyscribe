import asyncio
import json
import shutil
from collections.abc import Iterator, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import huggingface_hub
import pytest
import uvicorn
from fake_core import stored_run
from fakes import WAIT_S, wait_until
from fastapi.testclient import TestClient

from pyscribe import __version__
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Failed
from pyscribe.jobs import remote
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import AUTH_ENV_VAR
from pyscribe.jobs.remote import RemoteError, RemoteRunner, RemoteTiming
from pyscribe.jobs.runners import CancelSignal, LocalRunner, Runner, RunningJob
from pyscribe.storage.runs import RunStore
from pyscribe.worker import server
from pyscribe.worker.server import create_app, main

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
AUTH = "fixture-credential"
FAST = RemoteTiming(status_every_s=0.0, retry_delay_s=0.0)
"""Ask the worker on every poll, upload again at once."""
HEADERS = {"Authorization": f"Bearer {AUTH}"}


@pytest.fixture(autouse=True)
def _port_is_not_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the probe of the port: these tests never listen, whatever runs on this computer."""
    monkeypatch.setattr(server, "ensure_port_is_free", lambda _host, _port: None)


@pytest.fixture(autouse=True)
def _worker_has_a_hugging_face_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Jobs separate speakers by default, which a worker without a token refuses."""
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_fictional")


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


def _poll_into(job: RunningJob, into: list[EngineEvent]) -> bool:
    """Poll once, keep the event; acknowledge a transcript as the app does once it is saved."""
    event = job.poll(0.05)
    if event is not None:
        into.append(event)
    if isinstance(event, Done):
        job.acknowledge()
    return job.finished


def test_health_needs_no_token(worker: Worker) -> None:
    answer = worker.client().get("/v1/health").json()

    assert answer == {"status": "ok", "version": __version__, "hf_token": True}


def test_requests_without_the_token_are_rejected(worker: Worker) -> None:
    client = worker.client()

    assert client.get("/v1/jobs/2026-11-26_12-00-00").status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.get("/v1/jobs/2026-11-26_12-00-00", headers=wrong).status_code == 401


def test_remote_round_trip(worker: Worker, local_run: tuple[Path, RunInfo]) -> None:
    run_dir, info = local_run
    runner = RemoteRunner("http://testserver", AUTH, client=worker.client, timing=FAST)

    job = runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())
    seen: list[EngineEvent] = []
    wait_until(lambda: _poll_into(job, seen), WAIT_S)

    assert isinstance(seen[-1], Done)
    texts = [u.text for u in seen[-1].transcript.utterances]
    assert texts[0].startswith("Hallo aus")
    assert texts[0].endswith("01-mic.flac")
    assert list(worker.store.root.iterdir()) == []  # the client deleted the finished job


def test_wrong_token_is_explained(worker: Worker, local_run: tuple[Path, RunInfo]) -> None:
    run_dir, info = local_run
    runner = RemoteRunner("http://testserver", "wrong", client=worker.client, timing=FAST)

    with pytest.raises(RemoteError, match="rejected the token"):
        runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())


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
        job = RemoteRunner("http://testserver", AUTH, client=w.client, timing=FAST).start(
            run_dir, info, TranscriptionOptions(), CancelSignal()
        )
        seen: list[EngineEvent] = []
        wait_until(lambda: _poll_into(job, seen), WAIT_S)
    finally:
        w.manager.shutdown()

    assert seen[-1] == Failed("Remote worker: RuntimeError: Grafikkarte überhitzt")


@pytest.mark.parametrize("device", list(ComputeDevice))
def test_the_worker_transcribes_on_the_device_the_client_chose(
    tmp_path: Path, local_run: tuple[Path, RunInfo], device: ComputeDevice
) -> None:
    w = Worker(tmp_path / "w", "engine_targets:say_device")
    try:
        run_dir, info = local_run
        job = RemoteRunner("http://testserver", AUTH, client=w.client, timing=FAST).start(
            run_dir, info, TranscriptionOptions(device=device), CancelSignal()
        )
        seen: list[EngineEvent] = []
        wait_until(lambda: _poll_into(job, seen), WAIT_S)
    finally:
        w.manager.shutdown()

    assert isinstance(seen[-1], Done)
    assert [u.text for u in seen[-1].transcript.utterances] == [f"on {device}"]


def test_remote_cancel_stops_and_removes_the_job(
    tmp_path: Path, local_run: tuple[Path, RunInfo]
) -> None:
    w = Worker(tmp_path / "w", "engine_targets:hang")
    try:
        run_dir, info = local_run
        job = RemoteRunner("http://testserver", AUTH, client=w.client, timing=FAST).start(
            run_dir, info, TranscriptionOptions(), CancelSignal()
        )
        wait_until(
            lambda: any(s.state is JobState.RUNNING for s in w.manager.statuses().values()), WAIT_S
        )
        job.cancel()
    finally:
        w.manager.shutdown()

    assert job.finished
    assert list(w.store.root.iterdir()) == []


def test_network_blips_while_polling_are_retried(
    worker: Worker, local_run: tuple[Path, RunInfo]
) -> None:
    blips = {"status": 1, "transcript": 2}
    upload_read_timeouts: list[object] = []

    def client() -> httpx2.Client:
        c = worker.client()

        def time_out(request: httpx2.Request) -> None:
            if request.method == "POST" and request.url.path.endswith("/jobs"):
                upload_read_timeouts.append(request.extensions["timeout"]["read"])
            if request.url.path.endswith("/transcript") and blips["transcript"]:
                blips["transcript"] -= 1
                msg = "simulated read timeout"
                raise httpx2.ReadTimeout(msg, request=request)

        def bad_gateway(response: httpx2.Response) -> None:
            if response.request.method == "GET" and blips["status"]:
                blips["status"] -= 1
                response.status_code = 502  # what a reverse proxy answers while the worker restarts

        c.event_hooks = {"request": [time_out], "response": [bad_gateway]}
        return c

    run_dir, info = local_run
    job = RemoteRunner("http://testserver", AUTH, client=client, timing=FAST).start(
        run_dir, info, TranscriptionOptions(), CancelSignal()
    )
    seen: list[EngineEvent] = []
    wait_until(lambda: _poll_into(job, seen), WAIT_S)

    assert blips == {"status": 0, "transcript": 0}
    assert isinstance(seen[-1], Done)
    assert upload_read_timeouts == [remote.UPLOAD_TIMEOUT.read]  # the worker stores before replying


def test_invalid_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="http"):
        RemoteRunner("gpu-box:41738", AUTH)


def test_raw_token_without_the_bearer_scheme_is_rejected(worker: Worker) -> None:
    response = worker.client().get("/v1/jobs/2026-11-26_12-00-00", headers={"Authorization": AUTH})

    assert response.status_code == 401


def test_job_that_cannot_be_queued_leaves_no_folder(
    tmp_path: Path, local_run: tuple[Path, RunInfo]
) -> None:
    store = RunStore(tmp_path / "worker")
    manager = JobManager(store, now=lambda: NOW)

    def broken_runner() -> Runner:
        msg = "no engine available"
        raise RuntimeError(msg)

    app = create_app(store, manager, AUTH, now=lambda: NOW, runner=broken_runner)
    run_dir, info = local_run

    with pytest.raises(RemoteError, match="500"):
        RemoteRunner(
            "http://testserver", AUTH, client=lambda: TestClient(app, raise_server_exceptions=False)
        ).start(run_dir, info, TranscriptionOptions(), CancelSignal())

    assert not store.root.exists() or list(store.root.iterdir()) == []


def test_old_job_whose_folder_is_locked_does_not_block_new_jobs(
    tmp_path: Path, local_run: tuple[Path, RunInfo], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [NOW]
    store = RunStore(tmp_path / "worker")
    manager = JobManager(store, now=lambda: clock[0])
    manager.start()
    app = create_app(
        store,
        manager,
        AUTH,
        now=lambda: clock[0],
        runner=lambda: LocalRunner("engine_targets:echo"),
    )
    run_dir, info = local_run
    runner = RemoteRunner("http://testserver", AUTH, client=lambda: TestClient(app), timing=FAST)
    try:
        runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())
        assert manager.wait_idle(timeout=WAIT_S)
        [old] = manager.statuses()
        clock[0] = NOW + timedelta(days=2)
        real_rename = Path.rename

        def rename_with_old_folder_in_use(self: Path, target: Path) -> Path:
            if self.name == old:  # on Windows, e.g. while a virus scanner reads a track
                msg = f"{self} is in use"
                raise PermissionError(msg)
            return real_rename(self, target)

        monkeypatch.setattr(Path, "rename", rename_with_old_folder_in_use)
        runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())  # purging fails
        assert manager.wait_idle(timeout=WAIT_S)
        assert old in manager.statuses()  # kept, so the next purge tries again
    finally:
        manager.shutdown()


def test_the_worker_serves_on_its_own_port_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not 8765 (the websockets default, which many local projects share)."""
    served: dict[str, object] = {}

    def serve(app: object, **options: object) -> None:
        del app
        served.update(options)

    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)
    monkeypatch.setattr(uvicorn, "run", serve)

    main(["--data-dir", str(tmp_path)])

    assert served == {"host": "127.0.0.1", "port": 41738}


def _upload(worker: Worker, track: str) -> httpx2.Response:
    manifest = {"options": {}, "tracks": [track]}
    return worker.client().post(
        "/v1/jobs",
        headers=HEADERS,
        data={"manifest": json.dumps(manifest)},
        files=[("files", (track, b"x"))],
    )


def _finished(worker: Worker, run_id: str) -> bool:
    current = worker.manager.status(run_id)
    return current is not None and current.state in FINISHED


def _post_without_token(worker: Worker, chunks: int) -> tuple[int, int]:
    """Feed body chunks straight to the ASGI app; return (status, chunks it read)."""
    boundary = "x"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/jobs",
        "raw_path": b"/v1/jobs",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", f"multipart/form-data; boundary={boundary}".encode())],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    read = 0
    sent: list[MutableMapping[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal read
        read += 1
        return {"type": "http.request", "body": b"-" * 1024, "more_body": read < chunks}

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    asyncio.run(worker.app(scope, receive, send))
    return sent[0]["status"], read


def test_unauthenticated_upload_is_refused_without_reading_the_body(worker: Worker) -> None:
    status, read = _post_without_token(worker, chunks=1000)

    assert status == 401
    assert read < 5
    assert list(worker.store.root.glob("*")) == []


def test_concurrent_deletes_of_a_finished_job_get_204_once_and_404_otherwise(
    worker: Worker,
) -> None:
    created = _upload(worker, "a.flac")
    run_id = created.json()["id"]
    wait_until(lambda: _finished(worker, run_id), WAIT_S)

    def delete(_: int) -> int:
        return worker.client().delete(f"/v1/jobs/{run_id}", headers=HEADERS).status_code

    with ThreadPoolExecutor(8) as pool:
        codes = sorted(pool.map(delete, range(8)))

    assert codes == [204] + [404] * 7


def test_a_delete_that_finds_the_folder_already_gone_gets_404(worker: Worker) -> None:
    """What a delete running at the same moment leaves: the status still known, the folder gone.

    The concurrent test above reaches this only when its threads happen to overlap.
    """
    run_id = _upload(worker, "a.flac").json()["id"]
    wait_until(lambda: _finished(worker, run_id), WAIT_S)
    shutil.rmtree(worker.store.run_dir(run_id))

    response = worker.client().delete(f"/v1/jobs/{run_id}", headers=HEADERS)

    assert response.status_code == 404
    assert response.json() == {"detail": f"No job {run_id}."}


@pytest.mark.parametrize(
    "name", ["a" * 129, "recording.json", "transcription.json", "Recording.JSON"]
)
def test_unusable_track_names_get_422(worker: Worker, name: str) -> None:
    response = _upload(worker, name)

    assert response.status_code == 422
    assert list(worker.store.root.glob("*")) == []


@pytest.mark.parametrize("token", ["bad\ntoken", "bad\x00token", "tökén"])
def test_a_token_that_cannot_be_sent_is_reported_as_such(
    worker: Worker, tmp_path: Path, token: str
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    track = TrackInfo(
        file="a.flac", label="Mic", kind=TrackKind.INPUT, device_name="m", sample_rate=1
    )
    info = RunInfo.model_construct(tracks=(track,))
    runner = RemoteRunner("http://testserver", token, client=worker.client, timing=FAST)

    with pytest.raises(RemoteError, match=r"token contains .*paste the token again"):
        runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())


def test_the_longest_allowed_track_name_is_accepted_and_the_job_can_be_cancelled(
    worker: Worker,
) -> None:
    created = _upload(worker, "a" * 124 + ".wav")  # 128 characters
    assert created.status_code == 201

    run_id = created.json()["id"]
    cancelled = worker.client().post(f"/v1/jobs/{run_id}/cancel", headers=HEADERS)

    assert cancelled.status_code == 202
    wait_until(lambda: _finished(worker, run_id))


def _finished_job_on_disk(root: Path) -> str:
    """Leave a finished job in a worker folder, as an earlier worker process would."""
    store, run_id = stored_run(root, NOW)
    store.save_status(run_id, JobStatus(state=JobState.DONE, finished_at=NOW))
    return run_id


def test_the_worker_deletes_jobs_that_finished_long_ago_when_it_starts(tmp_path: Path) -> None:
    root = tmp_path / "worker"
    old = _finished_job_on_disk(root)
    store = RunStore(root)
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    create_app(
        store, manager, AUTH, now=lambda: NOW + timedelta(days=2), runner=lambda: LocalRunner("x")
    )

    assert not store.run_dir(old).exists()
    assert manager.status(old) is None


def test_the_worker_keeps_recently_finished_jobs_when_it_starts(tmp_path: Path) -> None:
    root = tmp_path / "worker"
    recent = _finished_job_on_disk(root)
    store = RunStore(root)
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()

    create_app(store, manager, AUTH, now=lambda: NOW, runner=lambda: LocalRunner("x"))

    assert store.run_dir(recent).exists()
