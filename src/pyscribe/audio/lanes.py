"""The tracks of the recording under way as lanes of loudness, for the window to draw."""

import threading
from collections.abc import Callable
from dataclasses import dataclass

from pyscribe.audio.peaks import PEAKS_PER_SECOND
from pyscribe.audio.session import Session


@dataclass(frozen=True, slots=True)
class Lane:
    device_id: str
    name: str
    peaks: tuple[float, ...]
    """The loudest sample of each column, from 0 to 1, from the start of the recording."""


class Lanes:
    """Reads the lanes of the recorder's session, under the recorder's lock."""

    def __init__(self, lock: threading.RLock, session: Callable[[], Session | None]) -> None:
        self._lock = lock
        self._session = session

    def now(self, *, width: int, span_s: float) -> list[Lane]:
        """Return a lane per track in `width` columns for `span_s`, or the whole recording.

        The lanes share one scale, so a moment is in the same column in each; none without a
        recording.
        """
        with self._lock:
            session = self._session()
            if session is None:
                return []
            tracks = session.tracks
            span = max([round(span_s * PEAKS_PER_SECOND), *(track.peaks.count for track in tracks)])
            return [
                Lane(
                    track.device.id,
                    track.device.name,
                    tuple(track.peaks.columns(width=width, span=span)),
                )
                for track in tracks
            ]
