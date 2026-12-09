"""Running a summarizer's command: to its end, or ended with everything it started."""

import os
import shutil
import subprocess
import threading
from collections.abc import Sequence

from pyscribe.summary.process_tree import (
    Done,
    Jobs,
    OutputTooLongError,
    ProcessGroups,
    Tree,
    load_win32_jobs,
)
from pyscribe.summary.prompt import SummaryError

TIMEOUT_S = 600.0
OUTPUT_LIMIT = 16 << 20
"""More than a summarizer writes for any meeting; a program writing more is ended."""
CLOSING = "PyScribe is closing; the summary was stopped. Summarize again after the next start."
SYSTEM_JOBS: Jobs = load_win32_jobs() if os.name == "nt" else ProcessGroups()
"""What holds a summarizer's processes: job objects on Windows, process groups elsewhere."""


def find_program(name: str, install: str) -> str:
    """Return the path of a program on the PATH, or say how to install it."""
    found = shutil.which(name)
    if found is None:
        msg = f"The `{name}` command was not found. {install}"
        raise SummaryError(msg)
    return found


class Runner:
    """Runs the summarizers' commands until the app closes, which ends those still running."""

    def __init__(self, timeout_s: float = TIMEOUT_S, *, jobs: Jobs = SYSTEM_JOBS) -> None:
        """End a command, with everything it started, that has not answered after `timeout_s`."""
        self.timeout_s = timeout_s
        self._jobs = jobs
        self._lock = threading.Lock()
        self._running: set[Tree] = set()
        self._closing = False

    def shutdown(self) -> None:
        """End every running command with everything it started, and refuse to start another."""
        with self._lock:
            self._closing = True
            running = list(self._running)
        for tree in running:
            tree.end()

    def run(
        self, argv: Sequence[str], data: bytes, *, cwd: str, env: dict[str, str] | None, label: str
    ) -> Done:
        """Run `argv` with `data` on its standard input, in `cwd`; `label` names it in errors.

        Whatever it started ends with it, even what it left running.
        """
        with self._lock:
            if self._closing:
                raise SummaryError(CLOSING)
            try:
                tree = Tree(argv, cwd=cwd, env=env, jobs=self._jobs)
            except (OSError, ValueError) as error:
                msg = f"{label} could not be started: {error}"
                raise SummaryError(msg) from None
            self._running.add(tree)
        try:
            done = tree.finish(data, timeout_s=self.timeout_s, limit=OUTPUT_LIMIT)
        except subprocess.TimeoutExpired as error:
            msg = f"{label} did not answer within {self.timeout_s / 60:g} min; try again."
            raise SummaryError(msg) from error
        except OutputTooLongError:
            msg = f"{label} answered with more than {OUTPUT_LIMIT >> 20} MB, which no summary is."
            raise SummaryError(msg) from None
        finally:
            with self._lock:
                self._running.discard(tree)
        if self._closing:
            raise SummaryError(CLOSING)
        return done
