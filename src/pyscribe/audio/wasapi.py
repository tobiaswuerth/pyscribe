"""Windows audio through PyAudioWPatch: WASAPI inputs plus a loopback twin of every output."""

import numpy as np
import pyaudiowpatch as pa

from pyscribe.audio.backend import BlockCallback, Clock, MonotonicClock
from pyscribe.audio.mixdown import downmix
from pyscribe.audio.owned import OwnedStream
from pyscribe.audio.restarting import RestartingBackend
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id, distinct_ids

_LOOPBACK_SUFFIX = " [Loopback]"
_BUFFER_S = 0.02


class WasapiBackend(RestartingBackend):
    def __init__(self, clock: Clock | None = None) -> None:
        clock = clock or MonotonicClock()
        super().__init__(_Wasapi(clock), clock)


class _Wasapi:
    """PyAudioWPatch's PortAudio, as the Library of a RestartingBackend."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._pa: pa.PyAudio | None = None

    def restart(self) -> None:
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None
        self._instance()

    def scan(self) -> list[tuple[AudioDevice, int]]:
        audio = self._instance()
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
        return distinct_ids(found)

    def open(self, index: int, device: AudioDevice, on_block: BlockCallback) -> OwnedStream:
        channels, clock = device.channels, self._clock

        def callback(
            data: bytes | None, frames: int, _info: object, _flags: int
        ) -> tuple[None, int]:
            if data:
                samples = np.frombuffer(data, dtype=np.float32).reshape(frames, channels)
                on_block(downmix(samples), clock.now())
            return None, pa.paContinue

        stream = self._instance().open(
            format=pa.paFloat32,
            channels=channels,
            rate=device.sample_rate,
            input=True,
            input_device_index=index,
            frames_per_buffer=round(device.sample_rate * _BUFFER_S),
            stream_callback=callback,
        )
        return OwnedStream(active=stream.is_active, shut=(stream.stop_stream, stream.close))

    def _instance(self) -> pa.PyAudio:
        if self._pa is None:
            self._pa = pa.PyAudio()
        return self._pa
