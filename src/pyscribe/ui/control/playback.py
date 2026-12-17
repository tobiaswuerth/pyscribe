import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pyscribe.audio.playback import playback_envelope, playback_mp3, playback_waveform
from pyscribe.storage.runs import RunStore

type _Files = tuple[tuple[Path, int, int], ...]


class Playback:
    # The last mix and the last waveform are kept, in memory only: a player asks for the mix piece
    # by piece as it seeks, and the page draws the waveform again whenever it redraws.

    def __init__(self, store: Callable[[], RunStore]) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._kept: tuple[str, _Files, bytes] | None = None
        self._shape: tuple[str, _Files, int, list[float]] | None = None
        self._envelope: tuple[str, _Files, npt.NDArray[np.float32]] | None = None

    def mp3(self, run_id: str) -> bytes:
        with self._store().audio.reading(run_id) as paths:
            files = _stamped(run_id, paths)
            with self._lock:  # one mix at a time: the player asks for several pieces at once
                if self._kept is None or self._kept[:2] != (run_id, files):
                    self._kept = None  # the old mix is not held while the new one is made
                    self._kept = (run_id, files, playback_mp3(paths))
                return self._kept[2]

    def waveform(self, run_id: str, *, width: int) -> list[float]:
        with self._store().audio.reading(run_id) as paths:
            files = _stamped(run_id, paths)
            with self._lock:  # a long recording is decoded once at a time, as for the mix
                if self._shape is None or self._shape[:3] != (run_id, files, width):
                    self._shape = (run_id, files, width, playback_waveform(paths, width=width))
                return self._shape[3]

    def envelope(self, run_id: str) -> npt.NDArray[np.float32]:
        with self._store().audio.reading(run_id) as paths:
            files = _stamped(run_id, paths)
            with self._lock:
                if self._envelope is None or self._envelope[:2] != (run_id, files):
                    self._envelope = None
                    self._envelope = (run_id, files, playback_envelope(paths))
                return self._envelope[2]


def _stamped(run_id: str, paths: Sequence[Path]) -> _Files:
    if not paths:
        msg = f"The audio of {run_id} is deleted."
        raise FileNotFoundError(msg)
    return tuple((p, (s := p.stat()).st_mtime_ns, s.st_size) for p in paths)
