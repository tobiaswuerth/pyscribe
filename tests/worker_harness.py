"""A worker app with a job manager of its own, for the tests that talk to it."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from pyscribe.jobs.manager import JobManager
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


@contextmanager
def echo_worker(root: Path) -> Iterator[Worker]:
    """Run a worker whose engine echoes the tracks it gets, and stop its jobs afterwards."""
    worker = Worker(root, "engine_targets:echo")
    try:
        yield worker
    finally:
        worker.manager.shutdown()
