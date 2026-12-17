from collections.abc import Sequence
from multiprocessing.context import SpawnProcess
from typing import Never, override

from pyscribe.engine.api import EngineEvent
from pyscribe.engine.logs import Logged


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


class EndingProcess(StubbornProcess):
    @override
    def join(self, timeout: float | None = None) -> None:
        self.calls.append(("join", timeout))
        self._alive = False


class TimedPipe:
    """What the engine sends arrives at the times given; waiting for it moves the pipe's clock."""

    def __init__(
        self,
        arrivals: Sequence[tuple[float, EngineEvent | Logged]] = (),
        *,
        reading_s: float = 0.0,
        ends_at: float | None = None,
    ) -> None:
        self.now = 0.0
        self._arrivals = list(arrivals)
        self._reading_s = reading_s
        self._ends_at = ends_at

    def clock(self) -> float:
        return self.now

    def poll(self, timeout: float, /) -> bool:
        due = self._arrivals[0][0] if self._arrivals else self._ends_at
        if due is not None and due <= self.now + timeout:
            self.now = max(self.now, due)
            return True
        self.now += timeout
        return False

    def recv(self) -> EngineEvent | Logged:
        if not self._arrivals:
            raise EOFError
        self.now += self._reading_s
        return self._arrivals.pop(0)[1]

    def close(self) -> None:
        return None


class Ends:
    def send(self, item: str, /) -> None:
        del item

    def poll(self, timeout: float, /) -> bool:
        del timeout
        return False

    def recv(self) -> Never:
        raise EOFError

    def close(self) -> None:
        return None
