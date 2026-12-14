import threading
from collections.abc import Callable
from pathlib import Path

from pyscribe.audio.playback import playback_mp3
from pyscribe.storage.runs import RunStore

type _Files = tuple[tuple[Path, int, int], ...]


class Playback:
    # The last mix is kept, in memory only: a player asks for it piece by piece as it seeks.

    def __init__(self, store: Callable[[], RunStore]) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._kept: tuple[str, _Files, bytes] | None = None

    def mp3(self, run_id: str) -> bytes:
        paths = self._store().audio.paths(run_id)
        if not paths:
            msg = f"The audio of {run_id} is deleted."
            raise FileNotFoundError(msg)
        files = tuple((p, (s := p.stat()).st_mtime_ns, s.st_size) for p in paths)
        with self._lock:  # one mix at a time: the player asks for several pieces at once
            if self._kept is None or self._kept[:2] != (run_id, files):
                self._kept = None  # the old mix is not held while the new one is made
                self._kept = (run_id, files, playback_mp3(paths))
            return self._kept[2]
