from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fakes import FakeClock
from fastapi.testclient import TestClient

from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.runs import RunStore
from pyscribe.worker.server import Outside, create_app

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
AUTH = "fixture-credential"


def a_hugging_face_token() -> str:
    return "hf_fictional"


class Worker:
    def __init__(self, root: Path, target: str) -> None:
        self.store = RunStore(root)

        def runner() -> Runner:
            return LocalRunner(target)

        self.manager = JobManager(self.store, now=lambda: NOW, clock=FakeClock().now)
        self.manager.start()
        self.app = create_app(
            self.store,
            self.manager,
            AUTH,
            outside=Outside(now=lambda: NOW, runner=runner, stored_token=a_hugging_face_token),
        )

    def client(self) -> TestClient:
        return TestClient(self.app)


@contextmanager
def echo_worker(root: Path) -> Iterator[Worker]:
    worker = Worker(root, "engine_targets:echo")
    try:
        yield worker
    finally:
        worker.manager.shutdown()
