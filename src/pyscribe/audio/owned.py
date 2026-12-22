import logging
from collections.abc import Callable, Sequence

from pyscribe.audio.backend import device_errors

logger = logging.getLogger(__name__)


class OwnedStream:
    def __init__(self, *, active: Callable[[], bool], shut: Sequence[Callable[[], None]]) -> None:
        self._active = active
        self._shut = shut
        self._closed = False
        self._lost = False

    @property
    def active(self) -> bool:
        if self._closed or self._lost:
            return False
        try:
            with device_errors("Cannot ask the audio stream whether it runs"):
                return self._active()
        except OSError as error:
            self._lost = True
            logger.warning("An audio stream counts as lost: %s", error)
            return False

    def close(self) -> None:
        """Never raises, so stopping a recording always finishes.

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
