"""The worker when a second worker starts, when uploads were killed, and when files are in use."""

import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import uvicorn
from fake_core import ScriptedJob, ScriptedRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import AUTH_ENV_VAR
from pyscribe.storage.runs import RunStore
from pyscribe.worker import server
from pyscribe.worker.server import create_app, main

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
AUTH = "fixture-credential"
HEADERS = {"Authorization": f"Bearer {AUTH}"}


@pytest.fixture(autouse=True)
def _port_is_not_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the probe of the port: these tests never listen, whatever runs on this computer."""
    monkeypatch.setattr(server, "ensure_port_is_free", lambda _host, _port: None)


LOCKED = "The process cannot access the file because it is being used by another process"


def _folder(root: Path, name: str, age: timedelta, *, status: JobStatus | None = None) -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "01-mic.flac").write_bytes(b"audio")
    if status is not None:
        (path / "recording.json").write_text(
            json.dumps(
                {
                    "id": name,
                    "created": NOW.isoformat(),
                    "duration_s": 0.0,
                    "state": "complete",
                    "tracks": [
                        {
                            "file": "01-mic.flac",
                            "label": "Audio",
                            "kind": "file",
                            "device_name": "",
                            "sample_rate": 0,
                        }
                    ],
                    "source": "import",
                }
            ),
            encoding="utf-8",
        )
        (path / "transcription.json").write_text(status.model_dump_json(), encoding="utf-8")
    then = (NOW - age).timestamp()
    os.utime(path, (then, then))
    return path


def _start_worker(root: Path) -> tuple[TestClient, JobManager, RunStore]:
    store = RunStore(root)
    manager = JobManager(store, now=lambda: NOW)
    manager.load_existing()
    app = create_app(
        store, manager, AUTH, now=lambda: NOW, runner=lambda: ScriptedRunner(ScriptedJob())
    )
    return TestClient(app), manager, store


# One worker per data folder ------------------------------------------------------------------


def test_a_second_worker_on_the_same_data_folder_exits_and_leaves_the_first_ones_jobs_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = RunStore(tmp_path)
    run = "2026-11-26_10-00-00"
    finished = JobStatus(state=JobState.DONE, finished_at=datetime.now(UTC))
    _folder(tmp_path, run, timedelta(0), status=finished)
    exits: list[SystemExit] = []

    def serve_while_a_second_worker_starts(app: FastAPI, **_options: object) -> None:
        del app
        store.save_status(run, JobStatus(state=JobState.RUNNING, stage="Mic"))  # its live job
        try:
            main(["--data-dir", str(tmp_path)])
        except SystemExit as stopped:
            exits.append(stopped)

    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)
    monkeypatch.setattr(uvicorn, "run", serve_while_a_second_worker_starts)

    main(["--data-dir", str(tmp_path)])

    [stopped] = exits
    assert stopped.code == 1
    message = capsys.readouterr().err
    assert str(tmp_path) in message
    assert "already" in message
    assert "--data-dir" in message
    still_running = store.load_status(run)
    assert still_running is not None
    assert still_running.state is JobState.RUNNING  # the second worker did not fail it


def test_the_lock_of_a_worker_is_released_when_it_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)
    monkeypatch.setattr(uvicorn, "run", lambda *_args, **_options: None)

    main(["--data-dir", str(tmp_path)])
    main(["--data-dir", str(tmp_path)])  # would exit with the "already running" message otherwise


# Folders that never got a status ----------------------------------------------------------------


def test_old_folders_without_a_status_are_purged_when_the_worker_starts(tmp_path: Path) -> None:
    root = tmp_path / "worker"
    killed_upload = _folder(root, "2026-11-20_10-00-00", timedelta(days=2))
    running_upload = _folder(root, "2026-11-26_11-30-00", timedelta(minutes=30))
    kept = _folder(
        root,
        "2026-11-20_11-00-00",
        timedelta(days=2),
        status=JobStatus(state=JobState.DONE, finished_at=NOW),
    )
    stranger = root / "notes"
    stranger.mkdir()
    (stranger / "keep.txt").write_text("not a run", encoding="utf-8")
    os.utime(stranger, (0, 0))

    _start_worker(root)

    assert sorted(p.name for p in root.iterdir()) == sorted(
        [running_upload.name, kept.name, stranger.name]
    )
    assert not killed_upload.exists()


def test_a_folder_without_a_status_that_cannot_be_purged_is_logged_and_the_worker_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "worker"
    stuck = _folder(root, "2026-11-20_10-00-00", timedelta(days=2))

    def refuse(self: Path, target: Path) -> Path:
        del target
        msg = f"{self} {LOCKED}"
        raise PermissionError(msg)

    monkeypatch.setattr(Path, "rename", refuse)

    with caplog.at_level(logging.WARNING):
        _start_worker(root)

    assert (stuck / "01-mic.flac").exists()
    assert f"Cannot purge the folder {stuck.name} yet" in caplog.text


# Deleting a job whose files are in use --------------------------------------------------------


def test_deleting_a_job_whose_files_are_in_use_asks_the_client_to_retry_and_keeps_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "worker"
    run = "2026-11-26_10-00-00"
    _folder(root, run, timedelta(0), status=JobStatus(state=JobState.DONE, finished_at=NOW))
    client, manager, store = _start_worker(root)
    real_rename = Path.rename

    def rename(self: Path, target: Path) -> Path:
        if self.name == run:
            msg = f"{self} {LOCKED}"
            raise PermissionError(msg)
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)

    early = client.delete(f"/v1/jobs/{run}", headers=HEADERS)
    monkeypatch.setattr(Path, "rename", real_rename)
    late = client.delete(f"/v1/jobs/{run}", headers=HEADERS)

    assert early.status_code == 409
    assert "in use" in early.json()["detail"]
    assert "retry" in early.json()["detail"]
    assert late.status_code == 204
    assert not store.folders.run_dir(run).exists()
    assert manager.watch.status(run) is None
