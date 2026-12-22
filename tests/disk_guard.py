"""The tests write files but do not wait for the disk to have them: conftest.py puts this in place.

A program that keeps the disk busy slowed the flushes past the hang guards, and what outlives a
power cut is nothing a test can see.
"""

import os
from typing import Protocol

FLUSH = os.fsync


class Open(Protocol):
    def fileno(self) -> int: ...


def without_the_disk(fd: int | Open) -> None:
    os.fstat(fd if isinstance(fd, int) else fd.fileno())
