from collections.abc import Sequence

from pyscribe.domain.cuts import Cut, saved_cuts
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.ui.control.runs import RunReader, readable_info
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import WorkGuard

STILL_RECORDING = "Stop the recording before editing its audio."
CHANGED_MEANWHILE = (
    "The parts excluded changed in another window; close the editor and open it again."
)


class Cuts:
    """Parts of a recording left out of its transcription, playback, transcript and summary."""

    def __init__(self, services: Services, reader: RunReader, guard: WorkGuard) -> None:
        self._s = services
        self._reader = reader
        self._guard = guard

    def save(self, run_id: str, cuts: Sequence[Cut], *, before: Sequence[Cut]) -> None:
        def checked(info: RunInfo) -> tuple[Cut, ...]:
            if info.state is RecordingState.RECORDING:
                raise InvalidTransitionError(STILL_RECORDING)
            if info.cuts != tuple(before):
                raise InvalidTransitionError(CHANGED_MEANWHILE)
            return saved_cuts(cuts, duration_s=info.duration_s)

        with self._guard.work():
            readable_info(self._s.store, run_id)  # names a file it cannot read
            self._reader.transcript(run_id)
            self._s.store.cuts.change(run_id, checked)
        self._guard.changed()
