import logging
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import BinaryIO

from pyscribe.domain.held import retry_while_held

REPLACE_ATTEMPTS = 10
REPLACE_DELAY_S = 0.05
"""A settings or status file is small: whoever holds it lets go within half a second."""
STALE_TEMP_S = 3600.0
_TEMP_NAME = re.compile(r"\..+\.[a-z0-9_]{8}\.tmp")
"""What `tempfile.mkstemp` makes of the prefix and suffix used below."""
logger = logging.getLogger(__name__)


def write_text_atomic(
    path: Path, text: str, *, sleep: Callable[[float], None] = time.sleep
) -> None:
    write_atomic(path, lambda handle: handle.write(text.encode("utf-8")), sleep=sleep)


def write_atomic(
    path: Path, write: Callable[[BinaryIO], object], *, sleep: Callable[[float], None] = time.sleep
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(tmp, path, sleep)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _sync_folder(path.parent)


def _fsync_folder(folder: Path) -> None:
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _journal_commits_the_rename(folder: Path) -> None:
    """Windows cannot open a folder to sync it, and its journal commits the rename."""
    del folder


def _sync_folder(folder: Path) -> None:
    """Without it a power loss can bring the old file back."""
    sync = _journal_commits_the_rename if sys.platform == "win32" else _fsync_folder
    sync(folder)


def _replace(tmp: Path, path: Path, sleep: Callable[[float], None]) -> None:
    move = partial(tmp.replace, path)
    retry_while_held(move, attempts=REPLACE_ATTEMPTS, delay_s=REPLACE_DELAY_S, sleep=sleep)


def sweep_stale_temps(folder: Path) -> None:
    """Only old ones go, so a write in progress in another process is never touched."""
    oldest_kept = time.time() - STALE_TEMP_S
    try:
        entries = list(folder.iterdir())
    except FileNotFoundError:
        return
    for entry in entries:
        if not _TEMP_NAME.fullmatch(entry.name):
            continue
        try:
            if entry.stat().st_mtime < oldest_kept:
                entry.unlink()
        except OSError:
            logger.warning("Cannot remove the stale temp file %s", entry, exc_info=True)
