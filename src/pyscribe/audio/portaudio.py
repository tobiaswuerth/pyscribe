"""macOS microphones through sounddevice (PortAudio on Core Audio).

Core Audio shares input devices, so Teams or Zoom can use a microphone while PyScribe records it.
"""

import numpy as np
import numpy.typing as npt
import sounddevice as sd

from pyscribe.audio.backend import BlockCallback, Clock, MonotonicClock
from pyscribe.audio.mixdown import downmix
from pyscribe.audio.owned import OwnedStream
from pyscribe.audio.restarting import RestartingBackend
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id, distinct_ids

_BUFFER_S = 0.02


class PortAudioBackend(RestartingBackend):
    def __init__(self, clock: Clock | None = None) -> None:
        clock = clock or MonotonicClock()
        super().__init__(_SoundDevice(clock), clock)


class _SoundDevice:
    """sounddevice's PortAudio, as the Library of a RestartingBackend."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._started = True
        """sounddevice starts PortAudio when imported; a start that failed leaves it stopped."""

    def restart(self) -> None:
        # sounddevice documents these two calls for reading the devices afresh; it offers no
        # public equivalent. Stopping PortAudio that is not running fails.
        if self._started:
            sd._terminate()  # noqa: SLF001
            self._started = False
        sd._initialize()  # noqa: SLF001
        self._started = True

    def scan(self) -> list[tuple[AudioDevice, int]]:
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
        return distinct_ids(found)

    def open(self, index: int, device: AudioDevice, on_block: BlockCallback) -> OwnedStream:
        clock = self._clock

        def callback(
            data: npt.NDArray[np.float32], _frames: int, _time: object, _status: object
        ) -> None:
            on_block(downmix(data), clock.now())

        stream = sd.InputStream(
            samplerate=device.sample_rate,
            blocksize=round(device.sample_rate * _BUFFER_S),
            device=index,
            channels=device.channels,
            dtype="float32",
            callback=callback,
        )
        try:
            stream.start()
        except BaseException:
            stream.close(ignore_errors=True)
            raise

        def shut() -> None:
            try:
                stream.close(ignore_errors=True)
            except sd.PortAudioError as error:
                raise OSError(str(error)) from error

        return OwnedStream(active=lambda: stream.active, shut=(shut,))
