from collections.abc import Callable

from pyscribe.domain.cuts import Cut, with_cut, without_cut
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import WorkGuard

STILL_RECORDING = "Stop the recording before cutting parts of it."


class Cuts:
    """Parts of a recording left out of its transcription, playback, transcript and summary."""

    def __init__(self, services: Services, reader: RunReader, guard: WorkGuard) -> None:
        self._s = services
        self._reader = reader
        self._guard = guard

    def cut(self, run_id: str, start_s: float, end_s: float) -> None:
        self._change(
            run_id, lambda info: with_cut(info.cuts, start_s, end_s, duration_s=info.duration_s)
        )

    def restore(self, run_id: str, at_s: float) -> None:
        self._change(run_id, lambda info: without_cut(info.cuts, at_s))

    def _change(self, run_id: str, change: Callable[[RunInfo], tuple[Cut, ...]]) -> None:
        def checked(info: RunInfo) -> tuple[Cut, ...]:
            if info.state is RecordingState.RECORDING:
                raise InvalidTransitionError(STILL_RECORDING)
            return change(info)

        with self._guard.work():
            self._reader.transcript(run_id)  # names a file it cannot read
            self._s.store.cuts.change(run_id, checked)
        self._guard.changed()
