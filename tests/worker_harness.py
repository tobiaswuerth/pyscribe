from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fakes import FakeClock
from fastapi.testclient import TestClient

from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.storage.runs import RunStore
from pyscribe.worker.server import Outside, create_app

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
AUTH = "fixture-credential"


def a_hugging_face_token() -> str:
    return "hf_fictional"


class Worker:
    def __init__(self, root: Path, target: str) -> None:
        self.store = RunStore(root)

        self.manager = JobManager(self.store, now=lambda: NOW, clock=FakeClock().now)
        self.manager.start()
        self.engine = EngineHost(target)
        self.app = create_app(
            self.store,
            self.manager,
            AUTH,
            engine=self.engine,
            outside=Outside(now=lambda: NOW, stored_token=a_hugging_face_token),
        )

    def client(self) -> TestClient:
        return TestClient(self.app)

    def close(self) -> None:
        with ExitStack() as stack:
            stack.callback(self.engine.close)
            stack.callback(self.manager.shutdown)


@contextmanager
def echo_worker(root: Path) -> Iterator[Worker]:
    worker = Worker(root, "engine_targets:echo")
    try:
        yield worker
    finally:
        worker.close()
