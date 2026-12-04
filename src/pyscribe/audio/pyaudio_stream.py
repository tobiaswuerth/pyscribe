"""A PyAudio stream as PyScribe's InputStream; free of PyAudioWPatch so it is testable anywhere."""

import logging
from collections.abc import Callable
from typing import Protocol

logger = logging.getLogger(__name__)


class _PortAudioStream(Protocol):
    def is_active(self) -> bool: ...

    def stop_stream(self) -> None: ...

    def close(self) -> None: ...


class PyAudioStream:
    def __init__(self, stream: _PortAudioStream, release: Callable[[], None]) -> None:
        self._stream = stream
        self._release = release
        self._closed = False

    @property
    def active(self) -> bool:
        return not self._closed and self._stream.is_active()

    def close(self) -> None:
        """Release the stream. Never raises, so stopping a recording always finishes.

        PortAudio can fail to stop the stream of an unplugged device; what it delivered is
        already queued, and closing aborts the stream anyway.
        """
        if self._closed:
            return
        self._closed = True
        try:
            self._stream.stop_stream()
        except OSError:
            logger.warning("Audio stream did not stop cleanly; closing it anyway", exc_info=True)
        try:
            self._stream.close()
        except OSError:
            logger.warning("Audio stream did not close cleanly", exc_info=True)
        finally:
            self._release()
