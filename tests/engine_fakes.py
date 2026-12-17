from multiprocessing.context import SpawnProcess
from typing import override

from pyscribe.engine.api import EngineEvent


class StubbornProcess(SpawnProcess):
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.calls: list[tuple[str, float | None]] = []
        self._alive = True

    @override
    def start(self) -> None:
        return None

    @override
    def is_alive(self) -> bool:
        return self._alive

    @override
    def terminate(self) -> None:
        self.calls.append(("terminate", None))

    @override
    def kill(self) -> None:
        self.calls.append(("kill", None))
        self._alive = False

    @override
    def join(self, timeout: float | None = None) -> None:
        self.calls.append(("join", timeout))


class Ends:
    def send(self, item: str, /) -> None:
        del item

    def poll(self, timeout: float, /) -> bool:
        del timeout
        return False

    def recv(self) -> EngineEvent:
        raise EOFError

    def close(self) -> None:
        return None
