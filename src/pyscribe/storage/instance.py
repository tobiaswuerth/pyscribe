"""One PyScribe per settings file, and one worker per data folder.

A second instance would mark the first one's recording and transcriptions as interrupted when it
starts. The lock file sits next to the settings file (`settings.lock`), or in the worker's data
folder (`worker.lock`). Owner: the app or the worker, which creates it on start and never writes
to it; the operating system releases the lock when the process ends, even after a crash, so a
leftover file is harmless.
"""

import sys
from importlib import import_module
from pathlib import Path
from typing import BinaryIO, Protocol


class _Msvcrt(Protocol):
    LK_NBLCK: int

    def locking(self, fd: int, mode: int, nbytes: int, /) -> None: ...


class _Fcntl(Protocol):
    LOCK_EX: int
    LOCK_NB: int

    def flock(self, fd: int, operation: int, /) -> None: ...


def _lock_windows(handle: BinaryIO) -> None:
    msvcrt: _Msvcrt = import_module("msvcrt")
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)


def _lock_posix(handle: BinaryIO) -> None:
    fcntl: _Fcntl = import_module("fcntl")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock(handle: BinaryIO) -> None:
    lock = _lock_windows if sys.platform == "win32" else _lock_posix
    lock(handle)


class AlreadyRunningError(RuntimeError):
    pass


def hold_instance_lock(settings_path: Path, *, already_running: str | None = None) -> BinaryIO:
    """Lock the settings profile for this process. Keep the returned file open while running.

    `already_running` replaces the default message of the error for a refused lock.
    """
    path = settings_path.with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        _lock(handle)
    except OSError as error:
        handle.close()
        msg = already_running or (
            f"PyScribe is already running with the settings in {settings_path}. Switch to that "
            "window, or close it before starting PyScribe again."
        )
        raise AlreadyRunningError(msg) from error
    return handle
