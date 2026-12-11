"""Retries for files that another program holds for a moment.

On Windows a file or folder that a virus scanner, an indexer or a player has open cannot be
replaced or renamed. That lasts moments, so the operation is tried again.
"""

from collections.abc import Callable


def retry_while_held[T](
    action: Callable[[], T], *, attempts: int, delay_s: float, sleep: Callable[[float], None]
) -> T:
    for _ in range(attempts - 1):
        try:
            return action()
        except PermissionError:
            sleep(delay_s)
    return action()
