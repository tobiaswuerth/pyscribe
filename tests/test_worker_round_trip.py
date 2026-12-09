"""The remote runner against a real worker app: jobs there and back, failures and purges."""

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import httpx2
import huggingface_hub
import pytest
from fakes import WAIT_S, wait_until
from fastapi.testclient import TestClient
from jobs_harness import wait_idle
from remote_harness import FAST
from worker_harness import AUTH, NOW, Worker, echo_worker

from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, Failed
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteError, RemoteRunner
from pyscribe.jobs.runners import CancelSignal, LocalRunner, Runner, RunningJob
from pyscribe.jobs.transport import UPLOAD_TIMEOUT
from pyscribe.storage.runs import RunStore
from pyscribe.worker.server import create_app


@pytest.fixture(autouse=True)
def _worker_has_a_hugging_face_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Jobs separate speakers by default, which a worker without a token refuses."""
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_fictional")


@pytest.fixture
def worker(tmp_path: Path) -> Iterator[Worker]:
    with echo_worker(tmp_path / "worker") as running:
        yield running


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
    assert list(worker.store.folders.root.iterdir()) == []  # the client deleted the finished job


def test_wrong_token_is_explained(worker: Worker, local_run: tuple[Path, RunInfo]) -> None:
    run_dir, info = local_run
    runner = RemoteRunner("http://testserver", "wrong", client=worker.client, timing=FAST)

    with pytest.raises(RemoteError, match="rejected the token"):
        runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())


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
            lambda: any(s.state is JobState.RUNNING for s in w.manager.watch.statuses().values()),
            WAIT_S,
        )
        job.cancel()
    finally:
        w.manager.shutdown()

    assert job.finished
    assert list(w.store.folders.root.iterdir()) == []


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
    assert upload_read_timeouts == [UPLOAD_TIMEOUT.read]  # the worker stores before replying


def test_invalid_url_is_rejected() -> None:
    with pytest.raises(ValueError, match="http"):
        RemoteRunner("gpu-box:41738", AUTH)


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

    assert not store.folders.root.exists() or list(store.folders.root.iterdir()) == []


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
        assert wait_idle(manager, timeout=WAIT_S)
        [old] = manager.watch.statuses()
        clock[0] = NOW + timedelta(days=2)
        real_rename = Path.rename

        def rename_with_old_folder_in_use(self: Path, target: Path) -> Path:
            if self.name == old:  # on Windows, e.g. while a virus scanner reads a track
                msg = f"{self} is in use"
                raise PermissionError(msg)
            return real_rename(self, target)

        monkeypatch.setattr(Path, "rename", rename_with_old_folder_in_use)
        runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())  # purging fails
        assert wait_idle(manager, timeout=WAIT_S)
        assert old in manager.watch.statuses()  # kept, so the next purge tries again
    finally:
        manager.shutdown()


@pytest.mark.parametrize("token", ["bad\ntoken", "bad\x00token", "tökén"])
def test_a_token_that_cannot_be_sent_is_reported_as_such(
    worker: Worker, tmp_path: Path, token: str
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    track = TrackInfo(
        file="a.flac", label="Mic", kind=TrackKind.INPUT, device_name="m", sample_rate=1
    )
    info = RunInfo(
        id="r", created=NOW, duration_s=1, state=RecordingState.COMPLETE, tracks=(track,)
    )
    runner = RemoteRunner("http://testserver", token, client=worker.client, timing=FAST)

    with pytest.raises(RemoteError, match=r"token contains .*paste the token again"):
        runner.start(run_dir, info, TranscriptionOptions(), CancelSignal())
