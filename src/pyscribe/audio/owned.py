"""A native device stream that is shut exactly once, whatever the audio API reports."""

import logging
from collections.abc import Callable, Sequence

from pyscribe.audio.backend import device_errors

logger = logging.getLogger(__name__)


class OwnedStream:
    def __init__(self, *, active: Callable[[], bool], shut: Sequence[Callable[[], None]]) -> None:
        """`shut` stops and closes the native stream."""
        self._active = active
        self._shut = shut
        self._closed = False

    @property
    def active(self) -> bool:
        return not self._closed and self._active()

    def close(self) -> None:
        """Shut the stream. Never raises, so stopping a recording always finishes.

        An audio API can fail to stop the stream of an unplugged device; what it delivered is
        already queued, and the remaining steps still run.
        """
        if self._closed:
            return
        self._closed = True
        for step in self._shut:
            try:
                with device_errors("Cannot shut the audio stream"):
                    step()
            except OSError:
                logger.warning("Audio stream did not shut cleanly", exc_info=True)
