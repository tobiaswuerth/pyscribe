import json
import socket
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import override

import pytest
from fake_core import ScriptedJob, ScriptedRunner
from fakes import FakeClock
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hang_guards import Watched, started_pid, wait_until
from jobs_harness import events_until_finished, wait_idle
from worker_main import main_without_port_check

from pyscribe import __version__
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import EngineRequest
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.protocol import AUTH_ENV_VAR, DEFAULT_PORT
from pyscribe.jobs.watch import JobWatch
from pyscribe.storage.runs import RunStore
from pyscribe.worker.server import Outside, create_app, ensure_port_is_free, main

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


class _ImpatientManager(JobManager):
    def __init__(self, store: RunStore, *, now: Callable[[], datetime]) -> None:
        super().__init__(store, now=now)
        self.watch = _ImpatientWatch(self._table)


class _ImpatientWatch(JobWatch):
    @override
    def wait_finished(self, run_id: str, timeout: float) -> bool:
        del timeout
        return super().wait_finished(run_id, 0.0)


def _app(
    tmp_path: Path,
    job: ScriptedJob,
    *,
    started: bool = False,
    impatient: bool = False,
    now: Callable[[], datetime] = lambda: NOW,
) -> tuple[TestClient, JobManager, RunStore]:
    store = RunStore(tmp_path / "worker")
    manager = (_ImpatientManager if impatient else JobManager)(store, now=now)
    if started:
        manager.start()
    app = create_app(
        store,
        manager,
        AUTH,
        engine=EngineHost(),
        outside=Outside(now=now, runner=lambda _engine: ScriptedRunner(job)),
    )
    return TestClient(app), manager, store


def _stored_run(store: RunStore) -> str:
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.FILE, device_name="", sample_rate=0
    )
    run_id, _ = store.folders.create(NOW)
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
    status = manager.watch.status(run_id)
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
    assert manager.watch.statuses() == {}
    assert not store.folders.root.exists()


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


def test_deleting_a_job_that_is_slow_to_stop_asks_the_client_to_retry(tmp_path: Path) -> None:
    stopped = threading.Event()
    client, manager, store = _app(
        tmp_path, ScriptedJob(hold_cancel=stopped), started=True, impatient=True
    )
    try:
        run_id = _upload(client)
        wait_until(lambda: _running(manager, run_id), what="the job to run")

        early = client.delete(f"/v1/jobs/{run_id}", headers=HEADERS)
        stopped.set()
        wait_idle(manager)
        late = client.delete(f"/v1/jobs/{run_id}", headers=HEADERS)
    finally:
        stopped.set()
        manager.shutdown()

    assert early.status_code == 409
    assert early.json()["detail"] == "The job is still stopping; retry."
    assert late.status_code == 204
    assert not store.folders.run_dir(run_id).exists()
    assert manager.watch.status(run_id) is None


def test_an_upload_purges_only_jobs_finished_more_than_a_day_ago(tmp_path: Path) -> None:
    stopped, clock = threading.Event(), [NOW]
    job = ScriptedJob(hold_cancel=stopped)
    client, manager, store = _app(tmp_path, job, started=True, now=lambda: clock[0])
    try:
        running = _upload(client)
        wait_until(lambda: _running(manager, running), what="the second job to run")
        queued = _upload(client)
        manager.cancel(queued)
        clock[0] = NOW + timedelta(days=1)
        third = _upload(client)
        after_a_day = set(manager.watch.statuses())
        clock[0] += timedelta(seconds=1)
        fourth = _upload(client)
        statuses = manager.watch.statuses()
    finally:
        stopped.set()
        manager.shutdown()

    assert after_a_day == {running, queued, third}
    assert set(statuses) == {running, third, fourth}
    assert all(store.folders.run_dir(r).is_dir() for r in statuses)
    assert not store.folders.run_dir(queued).exists()


def test_a_worker_without_a_token_is_refused(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)

    with pytest.raises(ValueError, match=rf"The worker needs a token; set {AUTH_ENV_VAR}\."):
        create_app(store, manager, "", engine=EngineHost(), outside=Outside(now=lambda: NOW))


def test_starting_the_worker_without_a_token_says_which_variable_to_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(AUTH_ENV_VAR, raising=False)

    with pytest.raises(SystemExit) as stopped:
        main_without_port_check(["--data-dir", str(tmp_path)])

    assert stopped.value.code == 2
    assert f"set {AUTH_ENV_VAR}" in capsys.readouterr().err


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

    main_without_port_check(["--data-dir", str(tmp_path)], serve, Outside(now=lambda: NOW))

    [answer] = answers
    assert answer["state"] == "failed"
    assert datetime.fromisoformat(str(answer["finished_at"])) == NOW
    assert "remote worker was restarted" in str(answer["error"])  # not "PyScribe was closed"


def test_a_stopped_worker_ends_its_engine_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = EngineHost("engine_targets:echo")
    job = engine.start(EngineRequest(tracks=("a.flac",), options=TranscriptionOptions()))
    process = Watched(started_pid(job._engine.process))
    events_until_finished(job)
    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)

    def serve(app: FastAPI, *, host: str, port: int) -> None:
        del app, host, port

    main_without_port_check(
        ["--data-dir", str(tmp_path)], serve, Outside(now=lambda: NOW, engine=lambda: engine)
    )

    assert process.ends()


def test_a_token_that_is_short_enough_to_guess_is_refused_with_a_way_to_make_one(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)

    with pytest.raises(ValueError, match=r"at least 16 characters.*secrets\.token_urlsafe"):
        create_app(store, manager, "short", engine=EngineHost(), outside=Outside(now=lambda: NOW))

    create_app(store, manager, "a" * 16, engine=EngineHost(), outside=Outside(now=lambda: NOW))


def test_starting_the_worker_with_a_short_token_exits_and_says_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(AUTH_ENV_VAR, "1234")

    with pytest.raises(SystemExit) as stopped:
        main_without_port_check(["--data-dir", str(tmp_path)])

    assert stopped.value.code == 2
    assert "secrets.token_urlsafe" in capsys.readouterr().err
    assert not (tmp_path / "worker.lock").exists()


@pytest.mark.parametrize("sign", ["ü", "\n", "\x7f"], ids=["umlaut", "line break", "control"])
def test_a_token_that_no_app_can_send_is_refused_with_a_way_to_make_one(
    tmp_path: Path, sign: str
) -> None:
    store = RunStore(tmp_path)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    token = f"0123456789{sign}0123456789"

    with pytest.raises(ValueError, match=r"non-ASCII characters.*secrets\.token_urlsafe"):
        create_app(store, manager, token, engine=EngineHost(), outside=Outside(now=lambda: NOW))


def test_blanks_around_the_token_of_the_worker_are_not_part_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(AUTH_ENV_VAR, f" {AUTH} ")
    answers: list[int] = []

    def serve(app: FastAPI, **_options: object) -> None:
        answers.append(TestClient(app).get("/v1/jobs/none", headers=HEADERS).status_code)

    main_without_port_check(["--data-dir", str(tmp_path)], serve, Outside(now=lambda: NOW))

    assert answers == [404]


@pytest.mark.parametrize("port", ["0", "65536", "99999", "-1", "http", "", "\u00b2"])
def test_a_port_that_is_not_one_is_refused_by_the_parser(
    port: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)

    with pytest.raises(SystemExit) as stopped:
        main(["--data-dir", str(tmp_path), "--port", port])

    assert stopped.value.code == 2
    assert "--port: must be a number from 1 to 65535" in capsys.readouterr().err


def test_a_port_in_use_is_reported_with_the_option_to_change_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(AUTH_ENV_VAR, AUTH)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]

        with pytest.raises(SystemExit) as stopped:
            main(["--data-dir", str(tmp_path), "--port", str(port)])

    message = capsys.readouterr().err
    assert stopped.value.code == 2
    assert f"Port {port} on 127.0.0.1 is not available" in message
    assert "Choose another with --port" in message


@pytest.mark.parametrize(
    ("host", "family"),
    [
        ("127.0.0.1", socket.AF_INET),
        ("192.0.2.7", socket.AF_INET),
        ("::1", socket.AF_INET6),
        ("2001:db8::7", socket.AF_INET6),
    ],
)
def test_the_port_is_tried_on_the_kind_of_address_the_worker_listens_on(
    host: str, family: socket.AddressFamily
) -> None:
    tried: list[tuple[tuple[str, int], socket.AddressFamily]] = []

    def listen(address: tuple[str, int], *, family: socket.AddressFamily) -> socket.socket:
        tried.append((address, family))
        return socket.socket()

    ensure_port_is_free(host, 41738, listen=listen)

    assert tried == [((host, 41738), family)]


def test_the_worker_version_and_help_name_the_worker_and_its_defaults(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("pyscribe-worker ")

    with pytest.raises(SystemExit):
        main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Default: 127.0.0.1" in help_text
    assert f"Default: {DEFAULT_PORT}" in help_text
    assert "Where uploaded jobs are kept" in help_text
    assert "worker" in help_text.split("--data-dir", 1)[1]


@pytest.mark.parametrize("stored", [None, "hf_fictional"])
def test_health_tells_the_version_and_whether_the_worker_has_a_hugging_face_token(
    tmp_path: Path, stored: str | None
) -> None:
    store = RunStore(tmp_path)
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)
    app = create_app(
        store,
        manager,
        AUTH,
        engine=EngineHost(),
        outside=Outside(now=lambda: NOW, stored_token=lambda: stored),
    )

    answer = TestClient(app).get("/v1/health").json()

    assert answer == {"status": "ok", "version": __version__, "hf_token": stored is not None}
