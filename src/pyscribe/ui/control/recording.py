from collections.abc import Callable

from pyscribe.audio.lanes import Lane
from pyscribe.audio.recorder import Recorder, RecorderStatus
from pyscribe.domain.devices import AudioDevice, RecorderState
from pyscribe.domain.runs import RunInfo
from pyscribe.ui.control.devices import Devices
from pyscribe.ui.control.state import WorkGuard
from pyscribe.ui.control.views import Saved


class Recording:
    def __init__(
        self,
        recorder: Recorder,
        devices: Devices,
        guard: WorkGuard,
        queue: Callable[[RunInfo], Saved],
    ) -> None:
        self._recorder = recorder
        self._devices = devices
        self._guard = guard
        self._queue = queue

    def status(self) -> RecorderStatus:
        return self._recorder.status()

    def lanes(self, *, width: int, span_s: float) -> list[Lane]:
        return self._recorder.lanes.now(width=width, span_s=span_s)

    def recordable(self) -> list[AudioDevice]:
        return [d for d in self._devices.listed if d.id in self._devices.selected]

    def start(self) -> str:
        with self._devices.listing:  # after a listing under way: a device it finds is recorded too
            devices = self.recordable()
            if not devices:
                msg = "Select at least one microphone or speaker to record."
                raise ValueError(msg)
            with self._guard.work():  # the recorder reports the recording once its devices open
                return self._recorder.start(devices)

    def pause_or_resume(self) -> None:
        if self._recorder.status().state is RecorderState.PAUSED:
            self._recorder.resume()
        else:
            self._recorder.pause()

    def stop(self) -> Saved:
        with self._guard.work():  # the recorder is idle once stopped; its run is still to be queued
            return self._queue(self._recorder.stop())
