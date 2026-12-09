"""The device streams that feed a recording's tracks.

Opening or closing a device can take seconds, so it happens while the recorder's lock is free.
Under the lock, a stream opened meanwhile is kept only if its recording still wants it; one that
arrives too late is closed again.
"""

import logging
import threading
from collections.abc import Callable

from pyscribe.audio.backend import AudioBackend, Clock, InputStream, listed_now
from pyscribe.audio.run_files import RunFiles
from pyscribe.audio.session import (
    Inbox,
    Session,
    Track,
    begin_closing,
    close_all,
    require_capturing,
)
from pyscribe.domain.devices import AudioDevice

logger = logging.getLogger(__name__)


class TrackStreams:
    """Opens a recording's devices, keeps or closes what opened while the lock was free.

    A lost device is opened again; a recording that can no longer capture has its streams closed.
    """

    def __init__(
        self,
        backend: AudioBackend,
        files: RunFiles,
        lock: threading.RLock,
        clock: Clock,
        current: Callable[[], Session | None],
    ) -> None:
        """`lock` is the recorder's; `current` returns the recording now running, under it."""
        self._backend = backend
        self._files = files
        self._lock = lock
        self._clock = clock
        self._current = current

    def open_track(self, session: Session, device: AudioDevice) -> Track:
        """Open the device first, so a failing stream leaves no file behind.

        A device that cannot be opened gets a lost track, which is opened again later.
        """
        inbox = Inbox()
        try:
            stream = self._backend.open_stream(device, inbox.put)
        except OSError as error:
            logger.warning("Cannot open %s, will try again: %s", device.name, error)
            return self._files.add_track(session, device, _UNAVAILABLE, inbox, problem=str(error))
        try:
            return self._files.add_track(session, device, stream, inbox)
        except BaseException:
            stream.close()
            raise

    def admit(
        self, session: Session, device: AudioDevice, stream: InputStream, inbox: Inbox
    ) -> bool:
        """Add a device opened while the lock was free, unless the recording moved on meanwhile.

        The caller holds the lock.
        """
        require_capturing(self._current(), session)
        if session.is_recording(device):
            return False
        self._files.add_track(session, device, stream, inbox)
        return True

    def reconnect(self, session: Session, track: Track) -> None:
        """Open a lost device again as the backend lists it now, without holding the lock."""
        listed = listed_now(self._backend, track.device)
        device = listed or track.device
        if device.sample_rate != track.device.sample_rate:
            self._report_rate_change(track, device)
            return
        try:
            stream = self._backend.open_stream(device, track.inbox.put)
        except OSError as error:
            if listed is not None:  # a device that is not listed is just unplugged
                self._report_problem(
                    track, f"{device.name} is present but cannot be opened: {error}"
                )
            return
        # It counts as back once audio arrives (see `Track.lost`), so a dead device does not flap.
        with self._lock:
            current = (
                self._current() is session
                and track.open
                and not track.closing
                and session.failure is None
            )
            stale = track.stream if current else stream
            if current:
                track.stream, track.problem = stream, None
        stale.close()
        if current:
            logger.info("Opened %s again", device.name)

    def close_failed(self) -> None:
        """Close, outside the lock, the streams of a recording that can no longer capture."""
        with self._lock:
            session = self._current()
            if session is None or session.failure is None:
                return
            streams = begin_closing(session.tracks)
        close_all(streams)

    def fail(self, message: str) -> None:
        """Stop the running recording capturing for good, and close its streams.

        Stop still saves what was written; `message` tells the user why it stopped.
        """
        with self._lock:
            session = self._current()
            if session is not None:
                session.fail(message, at=self._clock.now())
        self.close_failed()

    def _report_rate_change(self, track: Track, device: AudioDevice) -> None:
        """Keep the device lost, since a track keeps the rate of its file, and say why once."""
        message = (
            f"{device.name} now runs at {device.sample_rate} Hz, not the "
            f"{track.device.sample_rate} Hz of its track. A track keeps one rate, so it stays "
            "silent until the device is set back; start a new recording to capture it at the new "
            "rate."
        )
        self._report_problem(track, message)

    def _report_problem(self, track: Track, message: str) -> None:
        """Show why a lost device stays lost, and log it once, not at every retry."""
        with self._lock:
            changed = track.problem != message
            track.problem = message
        if changed:
            logger.warning("%s", message)


class _UnavailableStream:
    """Stands in for the stream of a device that could not be opened: lost until reopened."""

    active = False

    def close(self) -> None:
        """Nothing to release."""


_UNAVAILABLE = _UnavailableStream()
