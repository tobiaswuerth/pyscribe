"""macOS microphones through sounddevice (PortAudio on Core Audio).

Core Audio shares input devices, so Teams or Zoom can use a microphone while PyScribe records it.
"""

import logging
import threading
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import sounddevice as sd

from pyscribe.audio.backend import BlockCallback, Clock, MonotonicClock
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id

_BUFFER_S = 0.02
logger = logging.getLogger(__name__)


class PortAudioStream:
    def __init__(self, stream: sd.InputStream, release: Callable[[], None]) -> None:
        self._stream = stream
        self._release = release
        self._closed = False

    @property
    def active(self) -> bool:
        return not self._closed and self._stream.active

    def close(self) -> None:
        """Release the stream. Never raises, so stopping a recording always finishes."""
        if self._closed:
            return
        self._closed = True
        try:
            self._stream.close(ignore_errors=True)
        except sd.PortAudioError:
            logger.warning("Audio stream did not close cleanly", exc_info=True)
        finally:
            self._release()


class PortAudioBackend:
    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or MonotonicClock()
        self._lock = threading.Lock()
        self._open_streams = 0

    def list_devices(self) -> list[AudioDevice]:
        with self._lock:
            if self._open_streams == 0:
                _rescan()
            return [device for device, _ in _scan()]

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> PortAudioStream:
        clock = self._clock

        def callback(
            data: npt.NDArray[np.float32], _frames: int, _time: object, _status: object
        ) -> None:
            on_block(data.mean(axis=1, dtype=np.float32), clock.now())

        with self._lock:
            index = next((i for d, i in _scan() if d.id == device.id), None)
            if index is None:
                msg = (
                    f"Audio device {device.name!r} is no longer available. Refresh the device list."
                )
                raise OSError(msg)
            try:
                stream = sd.InputStream(
                    samplerate=device.sample_rate,
                    blocksize=round(device.sample_rate * _BUFFER_S),
                    device=index,
                    channels=device.channels,
                    dtype="float32",
                    callback=callback,
                )
                stream.start()
            except sd.PortAudioError as error:
                raise OSError(str(error)) from error
            self._open_streams += 1
        return PortAudioStream(stream, self._release)

    def _release(self) -> None:
        with self._lock:
            self._open_streams -= 1


def _rescan() -> None:
    # PortAudio lists devices plugged in after start-up only once re-initialised; sounddevice
    # documents these two calls for that and offers no public equivalent.
    sd._terminate()  # noqa: SLF001
    sd._initialize()  # noqa: SLF001


def _scan() -> list[tuple[AudioDevice, int]]:
    found: list[tuple[AudioDevice, int]] = []
    for index, info in enumerate(sd.query_devices()):
        channels = int(info["max_input_channels"])
        if channels < 1:
            continue
        name = str(info["name"])
        device = AudioDevice(
            id=device_id(DeviceKind.INPUT, name),
            name=name,
            kind=DeviceKind.INPUT,
            sample_rate=int(info["default_samplerate"]),
            channels=channels,
        )
        found.append((device, index))
    return found
