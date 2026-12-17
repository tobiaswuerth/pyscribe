"""The engine process's warnings and errors, passed to the process that started it.

The engine has no log file of its own: one file written by two processes breaks when it rotates.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import override


@dataclass(frozen=True, slots=True)
class Logged:
    name: str
    level: int
    message: str
    created: float
    msecs: float
    process: str


class ToParent(logging.Handler):
    def __init__(self, send: Callable[[Logged], None]) -> None:
        super().__init__(logging.WARNING)  # libraries log their progress as INFO, a line a stage
        self._send = send

    @override
    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._send(
                Logged(
                    record.name,
                    record.levelno,
                    self.format(record),
                    record.created,
                    record.msecs,
                    record.processName or "",
                )
            )
        except Exception:  # noqa: BLE001
            self.handleError(record)


def forward_to_parent(send: Callable[[Logged], None]) -> Callable[[], None]:
    handler, root = ToParent(send), logging.getLogger()
    root.addHandler(handler)
    logging.captureWarnings(capture=True)
    return partial(root.removeHandler, handler)


def log_again(logged: Logged) -> None:
    record = logging.makeLogRecord(
        {
            "name": logged.name,
            "levelno": logged.level,
            "levelname": logging.getLevelName(logged.level),
            "msg": logged.message,
            "created": logged.created,
            "msecs": logged.msecs,
            "processName": logged.process,
        }
    )
    logging.getLogger(logged.name).handle(record)
