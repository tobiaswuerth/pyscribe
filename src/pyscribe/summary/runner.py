import os
import shutil
import subprocess
import threading
from collections.abc import Sequence

from pyscribe.summary.process_tree import (
    Done,
    ExitWait,
    Jobs,
    OutputTooLongError,
    OutputUnfinishedError,
    ProcessGroups,
    Tree,
    load_win32_jobs,
    wait_for_exit,
)
from pyscribe.summary.prompt import SummaryError

TIMEOUT_S = 600.0
OUTPUT_LIMIT = 16 << 20
"""More than a summarizer writes for any meeting."""
CLOSING = "PyScribe is closing; the summary was stopped. Summarize again after the next start."
SYSTEM_JOBS: Jobs = load_win32_jobs() if os.name == "nt" else ProcessGroups()


def find_program(name: str, install: str) -> str:
    found = shutil.which(name)
    if found is None:
        msg = f"The `{name}` command was not found. {install}"
        raise SummaryError(msg)
    return found


class Runner:
    def __init__(
        self,
        timeout_s: float = TIMEOUT_S,
        *,
        jobs: Jobs = SYSTEM_JOBS,
        wait: ExitWait = wait_for_exit,
    ) -> None:
        self.timeout_s = timeout_s
        self._jobs = jobs
        self._wait = wait
        self._lock = threading.Lock()
        self._running: set[Tree] = set()
        self._closing = False

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            running = list(self._running)
        for tree in running:
            tree.end()

    def run(
        self, argv: Sequence[str], data: bytes, *, cwd: str, env: dict[str, str] | None, label: str
    ) -> Done:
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
            done = tree.finish(data, timeout_s=self.timeout_s, limit=OUTPUT_LIMIT, wait=self._wait)
        except subprocess.TimeoutExpired as error:
            self._check_not_closing()
            msg = f"{label} did not answer within {self.timeout_s / 60:g} min; try again."
            raise SummaryError(msg) from error
        except OutputTooLongError:
            self._check_not_closing()
            msg = f"{label} answered with more than {OUTPUT_LIMIT >> 20} MB, which no summary is."
            raise SummaryError(msg) from None
        except OutputUnfinishedError:
            self._check_not_closing()
            msg = f"{label} ended, but something it started kept its answer open; try again."
            raise SummaryError(msg) from None
        finally:
            with self._lock:
                self._running.discard(tree)
        self._check_not_closing()
        return done

    def _check_not_closing(self) -> None:
        # Whatever else went wrong, the summary ended because PyScribe is closing.
        if self._closing:
            raise SummaryError(CLOSING)
