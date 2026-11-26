"""Windows audio through PyAudioWPatch: WASAPI inputs plus a loopback twin of every output."""

import logging
import threading
from collections.abc import Callable
from typing import Protocol

import numpy as np
import pyaudiowpatch as pa

from pyscribe.audio.backend import BlockCallback, Clock, MonotonicClock
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id

_LOOPBACK_SUFFIX = " [Loopback]"
_BUFFER_S = 0.02
logger = logging.getLogger(__name__)


class _PortAudioStream(Protocol):
    def is_active(self) -> bool: ...

    def stop_stream(self) -> None: ...

    def close(self) -> None: ...


class WasapiStream:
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


class WasapiBackend:
    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or MonotonicClock()
        self._lock = threading.Lock()
        self._pa: pa.PyAudio | None = None
        self._open_streams = 0

    def list_devices(self) -> list[AudioDevice]:
        with self._lock:
            # PortAudio only sees devices plugged in after a re-initialisation.
            if self._open_streams == 0 and self._pa is not None:
                self._pa.terminate()
                self._pa = None
            return [device for device, _ in self._scan(self._instance())]

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> WasapiStream:
        channels, clock = device.channels, self._clock

        def callback(
            data: bytes | None, frames: int, _info: object, _flags: int
        ) -> tuple[None, int]:
            if data:
                samples = np.frombuffer(data, dtype=np.float32).reshape(frames, channels)
                on_block(samples.mean(axis=1, dtype=np.float32), clock.now())
            return None, pa.paContinue

        with self._lock:
            audio = self._instance()
            index = next((i for d, i in self._scan(audio) if d.id == device.id), None)
            if index is None:
                msg = (
                    f"Audio device {device.name!r} is no longer available. Refresh the device list."
                )
                raise OSError(msg)
            stream = audio.open(
                format=pa.paFloat32,
                channels=channels,
                rate=device.sample_rate,
                input=True,
                input_device_index=index,
                frames_per_buffer=round(device.sample_rate * _BUFFER_S),
                stream_callback=callback,
            )
            self._open_streams += 1
        return WasapiStream(stream, self._release)

    def _release(self) -> None:
        with self._lock:
            self._open_streams -= 1

    def _instance(self) -> pa.PyAudio:
        if self._pa is None:
            self._pa = pa.PyAudio()
        return self._pa

    @staticmethod
    def _scan(audio: pa.PyAudio) -> list[tuple[AudioDevice, int]]:
        wasapi = audio.get_host_api_info_by_type(pa.paWASAPI)["index"]
        found: list[tuple[AudioDevice, int]] = []
        for index in range(audio.get_device_count()):
            info = audio.get_device_info_by_index(index)
            if info["hostApi"] != wasapi or int(info["maxInputChannels"]) < 1:
                continue
            name = str(info["name"])
            kind = DeviceKind.OUTPUT if info.get("isLoopbackDevice") else DeviceKind.INPUT
            if kind is DeviceKind.OUTPUT:
                name = name.removesuffix(_LOOPBACK_SUFFIX)
            device = AudioDevice(
                id=device_id(kind, name),
                name=name,
                kind=kind,
                sample_rate=int(info["defaultSampleRate"]),
                channels=int(info["maxInputChannels"]),
            )
            found.append((device, index))
        return found
