import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import uvicorn
from fake_core import ScriptedJob, ScriptedRunner
from fakes import wait_until
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import AUTH_ENV_VAR
from pyscribe.storage.runs import RunStore
from pyscribe.worker import server
from pyscribe.worker.server import create_app, main

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
AUTH = "fixture-credential"
HEADERS = {"Authorization": f"Bearer {AUTH}"}
MANIFEST = json.dumps({"options": {}, "tracks": ["01-mic.flac"]})


def _upload(client: TestClient, name: str = "01-mic.flac") -> str:
    response = client.post(
        "/v1/jobs", headers=HEADERS, data={"manifest": MANIFEST}, files=[("files", (name, b"x"))]
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def _app(
    tmp_path: Path, job: ScriptedJob, *, started: bool = False
) -> tuple[TestClient, JobManager, RunStore]:
    store = RunStore(tmp_path / "worker")
    manager = JobManager(store, now=lambda: NOW)
    if started:
        manager.start()
    app = create_app(store, manager, AUTH, now=lambda: NOW, runner=lambda: ScriptedRunner(job))
    return TestClient(app), manager, store


def _stored_run(store: RunStore) -> str:
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.FILE, device_name="", sample_rate=0
    )
    run_id, _ = store.create_run_dir(NOW)
    store.save_info(
        RunInfo(
            id=run_id,
            created=NOW,
            duration_s=0,
            state=RecordingState.COMPLETE,
            tracks=(track,),
            source="import",
        )
    )
    return run_id


def _running(manager: JobManager, run_id: str) -> bool:
    status = manager.status(run_id)
    return status is not None and status.state is JobState.RUNNING


def test_uploads_that_do_not_match_the_manifest_are_refused_and_nothing_is_stored(
    tmp_path: Path,
) -> None:
    client, manager, store = _app(tmp_path, ScriptedJob())

    response = client.post(
        "/v1/jobs",
        headers=HEADERS,
        data={"manifest": MANIFEST},
        files=[("files", ("other.flac", b"x"))],
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Uploaded files must match manifest tracks."
    assert manager.statuses() == {}
    assert not store.root.exists()


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/v1/jobs/missing"),
        ("post", "/v1/jobs/missing/cancel"),
        ("get", "/v1/jobs/missing/transcript"),
        ("delete", "/v1/jobs/missing"),
    ],
)
def test_unknown_jobs_are_not_found(tmp_path: Path, method: str, path: str) -> None:
    client, _, _ = _app(tmp_path, ScriptedJob())

    response = client.request(method, path, headers=HEADERS)

    assert response.status_code == 404
    assert response.json()["detail"] == "No job missing."


def test_the_transcript_of_an_unfinished_job_is_a_conflict(tmp_path: Path) -> None:
    client, _, _ = _app(tmp_path, ScriptedJob())
    run_id = _upload(client)

    response = client.get(f"/v1/jobs/{run_id}/transcript", headers=HEADERS)

    assert response.status_code == 409
    assert response.json()["detail"] == "The job has not finished."


def test_a_done_job_whose_transcript_file_is_gone_is_a_server_error(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "worker")
    run_id = _stored_run(store)
    store.save_status(run_id, JobStatus(state=JobState.DONE, finished_at=NOW))
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    client = TestClient(create_app(store, manager, AUTH, now=lambda: NOW))

    response = client.get(f"/v1/jobs/{run_id}/transcript", headers=HEADERS)

    assert response.status_code == 500
    assert response.json()["detail"] == "Transcript file missing."


def test_deleting_a_job_that_is_slow_to_stop_asks_the_client_to_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "CANCEL_WAIT_S", 0.0)
    stopped = threading.Event()
    client, manager, store = _app(tmp_path, ScriptedJob(hold_cancel=stopped), started=True)
    try:
        run_id = _upload(client)
        wait_until(lambda: _running(manager, run_id))

        early = client.delete(f"/v1/jobs/{run_id}", headers=HEADERS)
        stopped.set()
        assert manager.wait_idle(timeout=30)
        late = client.delete(f"/v1/jobs/{run_id}", headers=HEADERS)
    finally:
        stopped.set()
        manager.shutdown()

    assert early.status_code == 409
    assert early.json()["detail"] == "The job is still stopping; retry."
    assert late.status_code == 204
    assert not store.run_dir(run_id).exists()
    assert manager.status(run_id) is None


def test_recent_and_unfinished_jobs_survive_the_purge_of_the_next_upload(tmp_path: Path) -> None:
    stopped = threading.Event()
    client, manager, store = _app(tmp_path, ScriptedJob(hold_cancel=stopped), started=True)
    try:
        running = _upload(client)
        wait_until(lambda: _running(manager, running))
        queued = _upload(client)
        manager.cancel(queued)  # finished just now: well inside the retention time
        third = _upload(client)

        statuses = manager.statuses()
    finally:
        stopped.set()
        manager.shutdown()

    assert set(statuses) == {running, queued, third}
    assert all(store.run_dir(r).is_dir() for r in statuses)


def test_a_worker_without_a_token_is_refused(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    manager = JobManager(store, now=lambda: NOW)

    with pytest.raises(ValueError, match=rf"The worker needs a token; set {AUTH_ENV_VAR}\."):
        create_app(store, manager, "", now=lambda: NOW)


def test_starting_the_worker_without_a_token_says_which_variable_to_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(AUTH_ENV_VAR, raising=False)

    with pytest.raises(SystemExit) as stopped:
        main(["--data-dir", str(tmp_path)])

    assert stopped.value.code == 2
    assert f"Set the {AUTH_ENV_VAR} environment variable" in capsys.readouterr().err


def test_a_restarted_worker_fails_the_jobs_a_crash_left_running_as_of_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path)
    run_id = _stored_run(store)
    store.save_status(run_id, JobStatus(state=JobState.RUNNING, stage="Transcribing"))
    answers: list[dict[str, object]] = []

    def serve(app: FastAPI, **_options: object) -> None:
        answers.append(TestClient(app).get(f"/v1/jobs/{run_id}", headers=HEADERS).json())

    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)
    monkeypatch.setattr(uvicorn, "run", serve)
    before = datetime.now(UTC)

    main(["--data-dir", str(tmp_path)])

    [answer] = answers
    assert answer["state"] == "failed"
    finished = datetime.fromisoformat(str(answer["finished_at"]))
    assert before - timedelta(seconds=1) <= finished <= datetime.now(UTC)
