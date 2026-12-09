"""Runs an engine target in a spawned child process, so Abort can kill it outright.

Threads cannot interrupt CUDA or CTranslate2 work, and killing the process is the only way to free
its GPU memory at once. The target is given as "module:function" and imported in the child only,
which keeps torch out of the parent process.
"""

import importlib
import multiprocessing as mp
import os
import queue
import threading
from typing import TYPE_CHECKING, cast

from pyscribe.domain.errors import describe
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, EngineTarget, Failed, Progress

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from multiprocessing.queues import Queue

KILL_TIMEOUT_S = 5.0
TELEMETRY_OFF = {"ORT_DISABLE_TELEMETRY": "1", "PYANNOTE_METRICS_ENABLED": "0"}
"""What the libraries of the engine process read before they import: on Linux, onnxruntime
otherwise writes a device id and a telemetry database into the user's cache, and pyannote reports
every diarization (duration, speaker settings, a session id) to its server. An explicit choice of
the user, made in the environment, is kept."""
_DRAIN_AFTER_EXIT_S = 1.0
_PARENT_WATCH_S = 5.0
"""How often the engine looks up while it waits for the app to end; it ends when the app does."""


def _resolve(target: str) -> EngineTarget:
    module, _, name = target.partition(":")
    return cast("EngineTarget", getattr(importlib.import_module(module), name))


def _exit_with_parent() -> None:
    """End this engine when the app ends: an app that was killed cannot terminate it."""
    parent = mp.parent_process()
    if parent is not None:
        while parent.is_alive():
            parent.join(_PARENT_WATCH_S)
        os._exit(1)


def _child(target: str, request_json: str, events: "Queue[EngineEvent]") -> None:
    for name, value in TELEMETRY_OFF.items():
        os.environ.setdefault(name, value)
    threading.Thread(target=_exit_with_parent, name="parent-watch", daemon=True).start()

    def report(stage: str, fraction: float) -> None:
        events.put(Progress(stage, fraction))

    try:
        transcript = _resolve(target)(EngineRequest.model_validate_json(request_json), report)
        events.put(Done(transcript))
    except BaseException as error:
        # Tell the parent why, then let the error end the process (traceback goes to stderr).
        events.put(Failed(describe(error)))
        raise
    finally:
        events.close()
        events.join_thread()


class EngineJob:
    def __init__(
        self, request: EngineRequest, target: str, kill_timeout_s: float = KILL_TIMEOUT_S
    ) -> None:
        """Run `target` on `request` in an engine process; stopping it waits `kill_timeout_s`."""
        self._kill_timeout_s = kill_timeout_s
        context = mp.get_context("spawn")
        self._events: Queue[EngineEvent] = context.Queue()
        self._process: BaseProcess = context.Process(
            target=_child,
            args=(target, request.model_dump_json(), self._events),
            name="pyscribe-engine",
            daemon=True,
        )
        self._process.start()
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
        """Next event, or None if none arrived within timeout. Ends with exactly one Done/Failed."""
        if self._finished:
            return None
        event = self._next(timeout)
        if event is None and not self._process.is_alive():
            event = self._next(_DRAIN_AFTER_EXIT_S) or Failed(
                f"The engine process exited unexpectedly (exit code {self._process.exitcode})."
            )
        if isinstance(event, Done | Failed):
            self._finish()
        return event

    def cancel(self) -> None:
        self._stop()
        self._finish()

    def _stop(self) -> None:
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(self._kill_timeout_s)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(self._kill_timeout_s)

    def _next(self, timeout: float) -> EngineEvent | None:
        try:
            return self._events.get(timeout=timeout)
        except queue.Empty:
            return None

    def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._process.join(self._kill_timeout_s)
        self._stop()  # an engine that hangs after its last event would keep its GPU memory
        self._events.close()
        self._events.cancel_join_thread()
