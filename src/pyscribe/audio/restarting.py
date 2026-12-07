"""Device streams that outlast a restart of the audio library they come from.

PortAudio reads the devices once, when it starts. A device that the system sets up again later
cannot be opened with what it read: a headset a call app switches to calls, a microphone a KVM
switch takes away and brings back. Only a restart reads the devices afresh, and a restart closes
every stream. So when a device fails to open, the backend restarts the library and opens all its
streams again in place: whoever holds one sees a gap of a few blocks, not a dead stream.

A device that still fails after a restart (unplugged, or held by another app) would interrupt
every other stream each time it is retried, so the next restart waits RESTART_WAIT_S, twice as
long after each further one that does not help, up to RESTART_WAIT_MAX_S. That is also how long
a device that comes back can take to be found.
"""

import logging
import math
import threading
from collections.abc import Callable
from typing import Protocol

from pyscribe.audio.backend import BlockCallback, Clock, MonotonicClock, device_errors
from pyscribe.audio.owned import OwnedStream
from pyscribe.domain.devices import AudioDevice

RESTART_WAIT_S = 4.0
RESTART_WAIT_MAX_S = 30.0
logger = logging.getLogger(__name__)


class _DescribedOtherwiseError(OSError):
    """The device is listed otherwise than the caller described it, from an older listing."""


class Library(Protocol):
    """An audio library that reads the devices when it starts, as PortAudio does."""

    def restart(self) -> None:
        """Start the library afresh; no stream of it is open. It also starts on first use."""
        ...

    def scan(self) -> list[tuple[AudioDevice, int]]:
        """List the devices as read at the last start, each with the index that opens it."""
        ...

    def open(self, index: int, device: AudioDevice, on_block: BlockCallback) -> OwnedStream: ...


class RestartingBackend:
    """An AudioBackend over a Library that restarts it when a device fails to open."""

    def __init__(self, library: Library, clock: Clock | None = None) -> None:
        self._library = library
        self._clock = clock or MonotonicClock()
        self._lock = threading.Lock()
        """Held around every use of the library, which streams share and a restart closes."""
        self._streams: set[_Stream] = set()
        self._wait = 0.0
        self._next_restart = -math.inf

    def list_devices(self) -> list[AudioDevice]:
        with self._lock, device_errors("Cannot list the audio devices"):
            if not self._streams:  # a restart interrupts nothing now, and finds new devices
                self._library.restart()
            return [device for device, _ in self._library.scan()]

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> "_Stream":
        with self._lock:
            stream = _Stream(device, on_block, self._close)
            try:
                native = self._open(device, on_block)
            except _DescribedOtherwiseError:
                raise  # the library lists it afresh already: a restart would change nothing
            except OSError:
                if self._clock.now() < self._next_restart:
                    raise
                native = self._restart_and_open(device, on_block)
            stream.attach(native)
            self._streams.add(stream)
        return stream

    def _restart_and_open(self, device: AudioDevice, on_block: BlockCallback) -> OwnedStream:
        now = self._clock.now()
        try:
            self._restart()
            native = self._open(device, on_block)
        except OSError:
            self._wait = min(max(2 * self._wait, RESTART_WAIT_S), RESTART_WAIT_MAX_S)
            self._next_restart = now + self._wait
            raise
        self._wait, self._next_restart = 0.0, -math.inf
        logger.info("Restarted the audio library to open %s again", device.name)
        return native

    def _restart(self) -> None:
        """Restart the library and open every stream again in place (hold the lock).

        Whatever fails on the way, every stream gets its native one back, or none: a stream left
        restarting would count as active for good and never be reopened by its holder.
        """
        natives: dict[_Stream, OwnedStream | None] = dict.fromkeys(self._streams)
        try:
            for stream in natives:
                native = stream.detach()
                if native is not None:
                    native.close()
            with device_errors("Cannot restart the audio library"):
                self._library.restart()
            for stream in natives:
                natives[stream] = self._reopen(stream)
        finally:
            for stream, native in natives.items():
                stream.attach(native)

    def _reopen(self, stream: "_Stream") -> OwnedStream | None:
        """Open a stream's device after a restart; None leaves it to its holder to reopen."""
        try:
            return self._open(stream.device, stream.on_block)
        except OSError as error:
            logger.info("%s did not open again after the restart: %s", stream.device.name, error)
            return None

    def _open(self, device: AudioDevice, on_block: BlockCallback) -> OwnedStream:
        """Open the device as described, which is how the library lists it now."""
        with device_errors(f"Cannot open {device.name!r}"):
            found = next(((d, i) for d, i in self._library.scan() if d.id == device.id), None)
            if found is None:
                msg = (
                    f"Audio device {device.name!r} is no longer available. Refresh the device list."
                )
                raise OSError(msg)
            listed, index = found
            if listed != device:  # came back otherwise, or another device took its name
                msg = (
                    f"Audio device {device.name!r} now runs at {listed.sample_rate} Hz with "
                    f"{listed.channels} channels. Refresh the device list."
                )
                raise _DescribedOtherwiseError(msg)
            return self._library.open(index, device, on_block)

    def _close(self, stream: "_Stream") -> None:
        with self._lock:
            self._streams.discard(stream)
            native = stream.detach(closing=True)
            if native is not None:
                native.close()


class _Stream:
    """A stream as its holder sees it: one and the same through restarts of the library."""

    def __init__(
        self, device: AudioDevice, on_block: BlockCallback, close: Callable[["_Stream"], None]
    ) -> None:
        self.device = device
        self.on_block = on_block
        self._close = close
        self._lock = threading.Lock()
        """Guards the native stream, so a restart never swaps it while `active` asks it."""
        self._native: OwnedStream | None = None
        self._restarting = False
        self._closed = False

    @property
    def active(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            # A restart opens it again or leaves it inactive: no need to react meanwhile.
            return self._restarting or (self._native is not None and self._native.active)

    def close(self) -> None:
        """Release the device. Idempotent; never raises."""
        self._close(self)

    def detach(self, *, closing: bool = False) -> OwnedStream | None:
        """Take the native stream away, for a restart or for good."""
        with self._lock:
            native, self._native = self._native, None
            self._closed = self._closed or closing
            self._restarting = not self._closed
        return native

    def attach(self, native: OwnedStream | None) -> None:
        with self._lock:
            self._native, self._restarting = native, False
