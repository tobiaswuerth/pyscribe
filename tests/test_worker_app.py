import asyncio
import json
import os
import shutil
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import httpx2
import pytest
from fake_core import stored_run
from fakes import FakeClock, make_old
from fastapi.testclient import TestClient
from hang_guards import wait_until
from pydantic import ValidationError
from starlette.types import Message
from worker_harness import AUTH, NOW, Worker, echo_worker
from worker_main import main_without_port_check

from pyscribe import __version__
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import AUTH_ENV_VAR, Manifest
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.runs import RunStore
from pyscribe.worker.server import Outside, create_app

HEADERS = {"Authorization": f"Bearer {AUTH}"}


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[Worker]:
    with echo_worker(tmp_path / "worker") as running:
        yield running


def test_health_needs_no_token(worker: Worker) -> None:
    answer = worker.client().get("/v1/health").json()

    assert answer == {"status": "ok", "version": __version__, "hf_token": True}


def test_requests_without_the_token_are_rejected(worker: Worker) -> None:
    client = worker.client()

    assert client.get("/v1/jobs/2026-11-26_12-00-00").status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.get("/v1/jobs/2026-11-26_12-00-00", headers=wrong).status_code == 401


@pytest.mark.parametrize("name", ["../evil.flac", r"..\evil.flac"])
def test_path_traversal_in_manifest_is_rejected(worker: Worker, name: str) -> None:
    response = _upload(worker, name)

    assert response.status_code == 422
    assert "must be a plain file name" in response.json()["detail"]
    assert not (worker.store.folders.root.parent / "evil.flac").exists()


def test_raw_token_without_the_bearer_scheme_is_rejected(worker: Worker) -> None:
    response = worker.client().get("/v1/jobs/2026-11-26_12-00-00", headers={"Authorization": AUTH})

    assert response.status_code == 401


def test_the_worker_serves_on_its_own_port_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not 8765 (the websockets default, which many local projects share)."""
    served: dict[str, object] = {}

    def serve(app: object, **options: object) -> None:
        del app
        served.update(options)

    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)

    main_without_port_check(["--data-dir", str(tmp_path)], serve)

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
    current = worker.manager.watch.status(run_id)
    return current is not None and current.state in FINISHED


def _post_without_token(worker: Worker, chunks: int) -> tuple[int, int]:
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
    sent: list[Message] = []

    async def receive() -> Message:
        nonlocal read
        read += 1
        return {"type": "http.request", "body": b"-" * 1024, "more_body": read < chunks}

    async def send(message: Message) -> None:
        sent.append(message)

    asyncio.run(worker.app(scope, receive, send))
    return sent[0]["status"], read


def test_unauthenticated_upload_is_refused_without_reading_the_body(worker: Worker) -> None:
    status, read = _post_without_token(worker, chunks=1000)

    assert status == 401
    assert read < 5
    assert list(worker.store.folders.root.glob("*")) == []


def test_concurrent_deletes_of_a_finished_job_get_204_once_and_404_otherwise(
    worker: Worker,
) -> None:
    created = _upload(worker, "a.flac")
    run_id = created.json()["id"]
    wait_until(lambda: _finished(worker, run_id), what="the worker to finish the job")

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
    wait_until(lambda: _finished(worker, run_id), what="the worker to finish the job")
    shutil.rmtree(worker.store.folders.run_dir(run_id))

    response = worker.client().delete(f"/v1/jobs/{run_id}", headers=HEADERS)

    assert response.status_code == 404
    assert response.json() == {"detail": f"No job {run_id}."}
    assert worker.client().get(f"/v1/jobs/{run_id}", headers=HEADERS).status_code == 404


@pytest.mark.parametrize(
    "name",
    [
        "a" * 129,
        "recording.json",
        "transcription.json",
        "Recording.JSON",
        "transcription.json.",
        "transcription.json ",
        "a.flac::$DATA",
        "NUL.flac",
        "com1",
        "COM¹.flac",
        "CONIN$",
        "COM0.flac",
        "lpt0",
        "NUL .flac",
        "a<b.flac",
        "a\x01.flac",
        "\U0001f600" * 64,
        "é" * 128,
    ],
)
def test_unusable_track_names_get_422(worker: Worker, name: str) -> None:
    response = _upload(worker, name)

    assert response.status_code == 422
    assert list(worker.store.folders.root.glob("*")) == []


def test_the_longest_allowed_track_name_is_accepted_and_the_job_can_be_cancelled(
    worker: Worker,
) -> None:
    created = _upload(worker, "a" * 124 + ".wav")
    assert created.status_code == 201

    run_id = created.json()["id"]
    cancelled = worker.client().post(f"/v1/jobs/{run_id}/cancel", headers=HEADERS)

    assert cancelled.status_code == 202
    wait_until(lambda: _finished(worker, run_id), what="the worker to finish the job")


def _finished_job_on_disk(root: Path) -> str:
    store, run_id = stored_run(root, NOW)
    store.save_status(run_id, JobStatus(state=JobState.DONE, finished_at=NOW))
    return run_id


def test_the_worker_deletes_jobs_that_finished_long_ago_when_it_starts(tmp_path: Path) -> None:
    root = tmp_path / "worker"
    old = _finished_job_on_disk(root)
    store = RunStore(root)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing()

    create_app(
        store,
        manager,
        AUTH,
        engine=EngineHost(),
        outside=Outside(now=lambda: NOW + timedelta(days=2), runner=LocalRunner),
    )

    assert not store.folders.run_dir(old).exists()
    assert manager.watch.status(old) is None


def test_the_worker_keeps_recently_finished_jobs_when_it_starts(tmp_path: Path) -> None:
    root = tmp_path / "worker"
    recent = _finished_job_on_disk(root)
    store = RunStore(root)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing()

    create_app(
        store,
        manager,
        AUTH,
        engine=EngineHost(),
        outside=Outside(now=lambda: NOW, runner=LocalRunner),
    )

    assert store.folders.run_dir(recent).exists()


@pytest.mark.parametrize(
    "transcript", [None, b"{broken", b"\xff\xfe"], ids=["missing", "no JSON", "no UTF-8"]
)
def test_a_finished_job_without_a_readable_transcript_says_it_is_gone(
    tmp_path: Path, transcript: bytes | None
) -> None:
    root = tmp_path / "worker"
    run_id = _finished_job_on_disk(root)
    store = RunStore(root)
    if transcript is not None:
        (store.folders.run_dir(run_id) / "transcript.json").write_bytes(transcript)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    manager.load_existing()
    app = create_app(
        store,
        manager,
        AUTH,
        engine=EngineHost(),
        outside=Outside(now=lambda: NOW, runner=LocalRunner),
    )

    response = TestClient(app).get(f"/v1/jobs/{run_id}/transcript", headers=HEADERS)

    assert response.status_code == 410
    assert response.json() == {
        "detail": "This job's transcript is missing or damaged on the worker; transcribe again."
    }


def _worker_app(root: Path, now: datetime) -> tuple[RunStore, JobManager]:
    store = RunStore(root)
    manager = JobManager(store, now=lambda: now, clock=FakeClock().now)
    manager.load_existing()
    create_app(
        store,
        manager,
        AUTH,
        engine=EngineHost(),
        outside=Outside(now=lambda: now, runner=LocalRunner),
    )
    return store, manager


@pytest.mark.parametrize(
    "status",
    [
        JobStatus(state=JobState.DONE),
        JobStatus(state=JobState.DONE, finished_at=NOW + timedelta(days=30)),
        "{broken",
    ],
    ids=["without a finish time", "finished in the future", "unreadable status"],
)
def test_a_finished_job_without_a_usable_finish_time_goes_once_its_folder_is_old(
    tmp_path: Path, status: JobStatus | str
) -> None:
    root = tmp_path / "worker"
    store, run_id = stored_run(root, NOW)
    if isinstance(status, JobStatus):
        store.save_status(run_id, status)
    else:
        (store.folders.run_dir(run_id) / "transcription.json").write_text(status, encoding="utf-8")
    make_old(store.folders.run_dir(run_id))

    store, manager = _worker_app(root, NOW + timedelta(days=2))

    assert not store.folders.run_dir(run_id).exists()
    assert manager.watch.status(run_id) is None


def test_a_job_whose_status_cannot_be_read_is_kept_while_its_folder_is_new(tmp_path: Path) -> None:
    root = tmp_path / "worker"
    store, run_id = stored_run(root, NOW)
    (store.folders.run_dir(run_id) / "transcription.json").write_text("{broken", encoding="utf-8")
    an_hour_ago = (NOW - timedelta(hours=1)).timestamp()
    os.utime(store.folders.run_dir(run_id), (an_hour_ago, an_hour_ago))

    store, _ = _worker_app(root, NOW)

    assert store.folders.run_dir(run_id).exists()


@pytest.mark.parametrize(
    "names",
    [("A.flac", "a.flac"), ("\u00e9.flac", "e\u0301.flac"), ("\u1e9b\u0323.flac", "\u1e69.flac")],
    ids=["case", "unicode form", "case after the unicode form"],
)
def test_track_names_that_one_folder_cannot_tell_apart_get_422(
    worker: Worker, names: tuple[str, str]
) -> None:
    manifest = {"options": {}, "tracks": list(names)}

    response = worker.client().post(
        "/v1/jobs",
        headers=HEADERS,
        data={"manifest": json.dumps(manifest)},
        files=[("files", (name, b"x")) for name in names],
    )

    assert response.status_code == 422
    assert list(worker.store.folders.root.glob("*")) == []


def test_a_finish_time_without_a_time_zone_does_not_keep_the_worker_from_starting(
    tmp_path: Path,
) -> None:
    root = tmp_path / "worker"
    store, run_id = stored_run(root, NOW)
    status = {"state": "done", "finished_at": "2020-01-01T00:00:00"}
    (store.folders.run_dir(run_id) / "transcription.json").write_text(
        json.dumps(status), encoding="utf-8"
    )
    make_old(store.folders.run_dir(run_id))

    store, _ = _worker_app(root, NOW + timedelta(days=2))

    assert not store.folders.run_dir(run_id).exists()


def test_a_track_name_no_file_system_can_store_is_refused() -> None:
    with pytest.raises(ValidationError, match="cannot be stored on every system"):
        Manifest(options=TranscriptionOptions(), tracks=("a\ud800.flac",))
