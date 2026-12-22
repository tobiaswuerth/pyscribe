import logging
import threading
from base64 import b64encode
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, override

import numpy as np
import numpy.typing as npt

from pyscribe.audio.peaks import ENVELOPE_PER_SECOND, columns, packed, unpacked
from pyscribe.audio.playback import playback_envelope, playback_mp3
from pyscribe.domain.transcript import AudioStamp
from pyscribe.domain.wave import StoredWave
from pyscribe.engine.audio_io import AudioDecodeError, HaltedError
from pyscribe.storage.runs import RunStore
from pyscribe.storage.stamps import audio_stamps
from pyscribe.storage.waves import Waves
from pyscribe.ui.control.outcome import REFUSALS
from pyscribe.ui.control.worker import Worker

type _Files = tuple[AudioStamp, ...]
type Shape = npt.NDArray[np.float32]
IDLE_S = 3600.0
logger = logging.getLogger(__name__)


class Reads[T](Protocol):
    def __call__(self, paths: Sequence[Path], *, halted: Callable[[], bool]) -> T: ...


class _LastRead[T]:
    """What was read of a recording's audio last: decoding hours of it takes many seconds.

    One recording is read at a time. A caller waits for its turn without holding its audio, and
    reading gives way to the deletion of the recording, so neither holds up the other.
    """

    def __init__(
        self, store: Callable[[], RunStore], reads: Reads[T], closing: Callable[[], bool]
    ) -> None:
        self._store = store
        self._reads = reads
        self._closing = closing
        self._turn = threading.Lock()
        self._last: tuple[str, _Files, T] | None = None

    def of(self, run_id: str) -> T:
        store = self._store()
        known = self._known(store, run_id)
        if known is not None:
            return known
        with self._turn:
            known = self._known(store, run_id)
            return known if known is not None else self._read(store, run_id)

    def _known(self, store: RunStore, run_id: str) -> T | None:
        with store.audio.reading(run_id) as paths:
            files = _stamped(run_id, paths)
        last = self._last
        if last is not None and last[:2] == (run_id, files):
            return last[2]
        return self._kept(store, run_id, files)

    def _read(self, store: RunStore, run_id: str) -> T:
        self._last = None  # not held in memory while the next one is made
        with store.audio.reading(run_id) as paths:
            files = _stamped(run_id, paths)
            try:
                read = self._reads(
                    paths, halted=lambda: self._closing() or store.audio.leaving(run_id)
                )
            except HaltedError:
                msg = f"The audio of {run_id} is being deleted, or PyScribe is closing."
                raise FileNotFoundError(msg) from None
            self._keep(store, run_id, files, read)
        self._last = (run_id, files, read)
        return read

    def _kept(self, store: RunStore, run_id: str, files: _Files) -> T | None:
        del store, run_id, files
        return None

    def _keep(self, store: RunStore, run_id: str, files: _Files, read: T) -> None:
        del store, run_id, files, read


class _LastWave(_LastRead[Shape]):
    """Also kept beside the audio, for the next time the recording is opened."""

    @override
    def _kept(self, store: RunStore, run_id: str, files: _Files) -> Shape | None:
        wave = Waves(store.folders).of(run_id, files, per_second=ENVELOPE_PER_SECOND)
        return None if wave is None else unpacked(wave.loudest, wave.peaks)

    @override
    def _keep(self, store: RunStore, run_id: str, files: _Files, read: Shape) -> None:
        loudest, peaks = packed(read)
        wave = StoredWave(
            audio=files,
            per_second=ENVELOPE_PER_SECOND,
            loudest=loudest,
            peaks=b64encode(peaks),
        )
        Waves(store.folders).keep(run_id, wave)


class Playback:
    def __init__(
        self,
        store: Callable[[], RunStore],
        *,
        read_shape: Reads[Shape] = playback_envelope,
        mix: Reads[bytes] = playback_mp3,
    ) -> None:
        self._waiting: deque[str] = deque()
        self._worker = Worker("waves", every_s=IDLE_S)
        self._waves = _LastWave(store, read_shape, lambda: self._worker.stopping)
        self._mixes = _LastRead(store, mix, lambda: self._worker.stopping)

    def start(self) -> None:
        self._worker.start(self._prepare)

    def stop(self) -> None:
        self._worker.stop()

    def soon(self, run_id: str) -> None:
        self._waiting.append(run_id)
        self._worker.wake()

    def _prepare(self) -> None:
        if not self._waiting:
            return
        run_id = self._waiting.popleft()
        self._worker.wake()  # for the next one, whatever becomes of this one
        try:
            self.envelope(run_id)
        except (*REFUSALS, AudioDecodeError) as error:
            logger.info("The wave of %s was not prepared: %s", run_id, error)

    def mp3(self, run_id: str) -> bytes:
        return self._mixes.of(run_id)

    def waveform(self, run_id: str, *, width: int) -> list[float]:
        shape = self.envelope(run_id)
        return columns(shape, width=width, span=len(shape))

    def envelope(self, run_id: str) -> Shape:
        return self._waves.of(run_id)


def _stamped(run_id: str, paths: Sequence[Path]) -> _Files:
    if not paths:
        msg = f"The audio of {run_id} is deleted."
        raise FileNotFoundError(msg)
    return audio_stamps(paths)
