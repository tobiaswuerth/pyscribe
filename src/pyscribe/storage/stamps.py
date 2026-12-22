from collections.abc import Iterable
from pathlib import Path

from pyscribe.domain.transcript import AudioStamp


def audio_stamps(paths: Iterable[Path]) -> tuple[AudioStamp, ...]:
    stats = ((path.name, path.stat()) for path in paths)
    return tuple(
        AudioStamp(file=name, size=stat.st_size, modified_ns=stat.st_mtime_ns)
        for name, stat in stats
    )
