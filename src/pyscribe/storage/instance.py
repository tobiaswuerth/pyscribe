"""One PyScribe per settings file.

A second instance would mark the first one's recording and transcriptions as interrupted when it
starts. The lock file sits next to the settings file (`settings.lock`). Owner: the app, which
creates it on start and never writes to it; the operating system releases the lock when the
process ends, even after a crash, so a leftover file is harmless.
"""

import sys
from pathlib import Path
from typing import BinaryIO

if sys.platform == "win32":
    import msvcrt

    def _lock(handle: BinaryIO) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

else:
    import fcntl

    def _lock(handle: BinaryIO) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


class AlreadyRunningError(RuntimeError):
    pass


def hold_instance_lock(settings_path: Path) -> BinaryIO:
    """Lock the settings profile for this process. Keep the returned file open while running."""
    path = settings_path.with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        _lock(handle)
    except OSError as error:
        handle.close()
        msg = (
            f"PyScribe is already running with the settings in {settings_path}. Switch to that "
            "window, or close it before starting PyScribe again."
        )
        raise AlreadyRunningError(msg) from error
    return handle
