"""Runs engine targets in a spawned child process that takes one job after another.

The process keeps what a job loaded, such as its models, for the next job. Threads cannot
interrupt CUDA or CTranslate2 work, and killing the process is the only way to free its GPU
memory at once: Abort ends it outright, and so does a job that fails. The target is given as
"module:function" and imported in the child only, which keeps torch out of the parent process.
"""

import importlib
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing.context import SpawnContext
from multiprocessing.process import BaseProcess
from typing import Protocol, cast

from pyscribe.domain.errors import describe
from pyscribe.domain.transcript import Word
from pyscribe.engine.api import (
    RUNTIME_TARGET,
    Done,
    EngineEvent,
    EngineRequest,
    EngineTarget,
    Failed,
    Progress,
    Recognized,
)
from pyscribe.engine.logs import Logged, forward_to_parent, log_again

SPAWN = mp.get_context("spawn")
KILL_TIMEOUT_S = 5.0
TELEMETRY_OFF = {"ORT_DISABLE_TELEMETRY": "1", "PYANNOTE_METRICS_ENABLED": "0"}
"""What the libraries of the engine process read before they import: on Linux, onnxruntime
otherwise writes a device id and a telemetry database into the user's cache, and pyannote reports
every diarization (duration, speaker settings, a session id) to its server. An explicit choice of
the user, made in the environment, is kept."""
_DRAIN_AFTER_EXIT_S = 1.0
_PARENT_WATCH_S = 5.0


class _Sending[T](Protocol):
    def send(self, item: T, /) -> None: ...
    def close(self) -> None: ...


class _Receiving[T](Protocol):
    def poll(self, timeout: float, /) -> bool: ...
    def recv(self) -> T: ...
    def close(self) -> None: ...


def _resolve(target: str) -> EngineTarget:
    module, _, name = target.partition(":")
    return cast("EngineTarget", getattr(importlib.import_module(module), name))


def _exit_with_parent() -> None:
    # An app that was killed cannot terminate it.
    parent = mp.parent_process()
    if parent is not None:
        while parent.is_alive():
            parent.join(_PARENT_WATCH_S)
        os._exit(1)


def watch_parent() -> None:
    threading.Thread(target=_exit_with_parent, name="parent-watch", daemon=True).start()


def _run(target: str, request_json: str, events: _Sending[EngineEvent]) -> None:
    def report(stage: str, fraction: float, stage_fraction: float | None = None, /) -> None:
        events.send(Progress(stage, fraction, stage_fraction))

    def keep(words: Sequence[Word]) -> None:
        events.send(Recognized(tuple(words)))

    try:
        request = EngineRequest.model_validate_json(request_json)
        transcript = _resolve(target)(request, report, keep)
        events.send(Done(transcript))
    except BaseException as error:
        # Tell the parent why and where, for its log, then let the error end the process.
        events.send(Failed(describe(error), "".join(traceback.format_exception(error))))
        raise


class _OneAtATime[T]:
    """Any thread of the engine may log, while its job reports from another."""

    def __init__(self, sending: _Sending[T]) -> None:
        self._sending = sending
        self._lock = threading.Lock()

    def send(self, item: T, /) -> None:
        with self._lock:
            self._sending.send(item)

    def close(self) -> None:
        with self._lock:
            self._sending.close()


def _serve(target: str, requests: _Receiving[str], sending: _Sending[EngineEvent | Logged]) -> None:
    for name, value in TELEMETRY_OFF.items():
        os.environ.setdefault(name, value)
    events = _OneAtATime(sending)
    stop_forwarding = forward_to_parent(events.send)
    watch_parent()
    try:
        while True:
            try:
                request_json = requests.recv()
            except EOFError:  # the app closed the engine
                return
            _run(target, request_json, events)
    finally:
        stop_forwarding()  # from here on, Python itself shows on stderr what is logged
        events.close()


@dataclass(frozen=True, slots=True)
class _Engine:
    process: BaseProcess
    requests: _Sending[str]
    events: _Receiving[EngineEvent | Logged]
    clock: Callable[[], float] = time.monotonic
    _lock: threading.Lock = field(default_factory=threading.Lock)
    """The thread that follows a job and the one that aborts it or closes the app may end the
    engine at once; a pipe closed twice at once fails on Windows."""
    _reading: threading.Lock = field(default_factory=threading.Lock)
    """Held while a message is read: two reads at once would tear it apart, and so would the end
    of the engine in the middle of one."""

    def next_event(self, timeout: float) -> EngineEvent | None:
        """Return the next event within the timeout, logging the records the engine sends first.

        A record ends the wait: what else is there is read too, as long as the wait lasts.
        """
        deadline = self.clock() + timeout
        try:
            while self.events.poll(timeout):
                item = self._received()
                if item is None:  # another thread read it first
                    timeout = max(0.0, deadline - self.clock())
                    continue
                if not isinstance(item, Logged):
                    return item
                log_again(item)
                if self.clock() >= deadline:
                    break
                timeout = 0.0
        # The engine has closed its end, or ended in the middle of a message, which trips an
        # assert of multiprocessing on Windows.
        except (EOFError, OSError, AssertionError):
            self.process.join(timeout)
        return None

    def _received(self) -> EngineEvent | Logged | None:
        with self._reading:
            return self.events.recv() if self.events.poll(0.0) else None

    def stop(self, timeout_s: float) -> None:
        with self._lock:
            reading = self._reading.acquire(timeout=timeout_s)
            try:
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(timeout_s)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(timeout_s)
                self.requests.close()
                self.events.close()
            finally:
                if reading:
                    self._reading.release()

    def end(self, timeout_s: float) -> None:
        self.requests.close()  # the engine ends once it reads the end of its requests
        deadline = self.clock() + timeout_s
        # Read on while it ends: records that fill the pipe would hold up its last send.
        while self.process.is_alive() and (left := deadline - self.clock()) > 0:
            self.next_event(left)
        self.stop(timeout_s)


class EngineHost:
    def __init__(
        self,
        target: str = RUNTIME_TARGET,
        kill_timeout_s: float = KILL_TIMEOUT_S,
        *,
        context: SpawnContext = SPAWN,
    ) -> None:
        self._target = target
        self._kill_timeout_s = kill_timeout_s
        self._context = context
        self._lock = threading.Lock()
        self._engine: _Engine | None = None
        self._job: EngineJob | None = None

    def start(self, request: EngineRequest) -> "EngineJob":
        with self._lock:
            if self._job is not None and not self._job.finished:
                msg = "The engine runs one job at a time."
                raise RuntimeError(msg)
            request_json = request.model_dump_json()
            if self._engine is None or not self._sent(self._engine, request_json):
                self._engine = self._spawn()
                self._engine.requests.send(request_json)
            self._job = EngineJob(self._engine, self._kill_timeout_s)
            return self._job

    def close(self) -> None:
        with self._lock:
            engine, self._engine, self._job = self._engine, None, None  # its job ends with it
        if engine is not None:
            engine.end(self._kill_timeout_s)

    def _sent(self, engine: _Engine, request_json: str) -> bool:
        try:
            engine.requests.send(request_json)
        except OSError:  # it ended, or was ended, since its last job
            engine.stop(self._kill_timeout_s)
            return False
        return True

    def _spawn(self) -> _Engine:
        # Pipes, not queues: Python's garbage collector releases a queue's semaphores at a moment
        # of its own, which can break multiprocessing's resource tracker and leak them.
        asked, asking = self._context.Pipe(duplex=False)
        receiving, sending = self._context.Pipe(duplex=False)
        process = self._context.Process(
            target=_serve,
            args=(self._target, asked, sending),
            name="pyscribe-engine",
            daemon=True,
        )
        process.start()
        asked.close()
        sending.close()  # the engine then holds the only writing end: the pipe ends when it does
        return _Engine(process, asking, receiving)


class EngineJob:
    def __init__(self, engine: _Engine, kill_timeout_s: float) -> None:
        self._engine = engine
        self._kill_timeout_s = kill_timeout_s
        self._finished = False

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def reference(self) -> str | None:
        return None

    def acknowledge(self) -> None:
        """Nothing to delete: an engine process keeps nothing once it has ended."""

    def poll(self, timeout: float) -> EngineEvent | None:
        # Ends with exactly one Done/Failed.
        if self._finished:
            return None
        event = self._engine.next_event(timeout)
        if event is None and not self._engine.process.is_alive():
            event = self._engine.next_event(_DRAIN_AFTER_EXIT_S) or Failed(
                "The engine process exited unexpectedly "
                f"(exit code {self._engine.process.exitcode})."
            )
        if isinstance(event, Done):
            self._finished = True
        elif isinstance(event, Failed):
            self._end()
        return event

    def cancel(self) -> None:
        if not self._finished:
            self._end()

    def _end(self) -> None:
        self._finished = True
        self._engine.stop(self._kill_timeout_s)  # also one that would hang after its last event
