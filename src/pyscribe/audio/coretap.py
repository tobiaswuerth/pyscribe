# Core Audio process taps (macOS 14.2 or later) read what a device plays without changing its
# output. macOS asks once for the "System Audio Recording" permission (granted to the terminal when
# started from one) while the tap starts; until it is answered the start blocks.


import logging
import threading

import catap
import numpy as np
import sounddevice as sd

from pyscribe.audio.backend import Block, BlockCallback, Clock, MonotonicClock, device_errors
from pyscribe.audio.mixdown import downmix
from pyscribe.audio.owned import OwnedStream
from pyscribe.audio.resample import LinearResampler
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id, distinct_ids

_FLOAT32_BITS = 32
START_TIMEOUT_S = 10.0
PERMISSION_HELP = (
    "Allow PyScribe (or the terminal that started it) under System Settings > Privacy & Security "
    "> Screen & System Audio Recording, then try again."
)
logger = logging.getLogger(__name__)


class _RateAdapter:
    """The track keeps the rate listed when the recording opened the device.

    The listing is cached and a device can change rate meanwhile (output switched to 44.1 kHz,
    AirPods in a call), so the track's rate cannot be taken from it again.
    """

    def __init__(self, device: AudioDevice) -> None:
        self._device = device
        self._rate = device.sample_rate
        self._resampler: LinearResampler | None = None

    def __call__(self, block: Block, rate: int) -> Block:
        if rate != self._rate:
            self._rate = rate
            self._resampler = None
            if rate != self._device.sample_rate:
                self._resampler = LinearResampler(rate, self._device.sample_rate)
                logger.warning(
                    "%s now runs at %d Hz; its track keeps %d Hz, so the audio is converted",
                    self._device.name,
                    rate,
                    self._device.sample_rate,
                )
        return block if self._resampler is None else self._resampler(block)


class CoreAudioTapBackend:
    def __init__(
        self, clock: Clock | None = None, *, start_timeout_s: float = START_TIMEOUT_S
    ) -> None:
        self._clock = clock or MonotonicClock()
        self._start_timeout_s = start_timeout_s
        self._names: dict[str, str] = {}

    def list_devices(self) -> list[AudioDevice]:
        # The nominal rate of an output device is the rate of its tap.
        found: list[tuple[AudioDevice, str]] = []
        with device_errors("Cannot list the audio devices"):
            for info in sd.query_devices():
                channels = int(info["max_output_channels"])
                if channels < 1:
                    continue
                name = str(info["name"])
                device = AudioDevice(
                    id=device_id(DeviceKind.OUTPUT, name),
                    name=name,
                    kind=DeviceKind.OUTPUT,
                    sample_rate=int(info["default_samplerate"]),
                    channels=channels,
                )
                found.append((device, name))
        listed = distinct_ids(found)
        self._names = {device.id: name for device, name in listed}
        return [device for device, _ in listed]

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> OwnedStream:
        clock = self._clock
        unusable = threading.Event()

        adapter = _RateAdapter(device)

        def on_buffer(buffer: catap.AudioBuffer) -> None:
            fmt = buffer.format
            if not fmt.is_float or fmt.bits_per_sample != _FLOAT32_BITS:
                # The stream turns inactive, so the recorder reports the device lost and reopens it
                # with the format it has now; nothing else would show that it went silent.
                if not unusable.is_set():
                    unusable.set()
                    logger.error("%s delivers an unexpected format: %s", device.name, fmt)
                return
            samples = np.frombuffer(buffer.data, dtype=np.float32)
            frames = samples.reshape(buffer.frame_count, fmt.num_channels)
            on_block(adapter(downmix(frames), round(fmt.sample_rate)), clock.now())

        name = self._names.get(device.id, device.name)
        try:
            session = catap.record_device(name, on_buffer=on_buffer)
        except Exception as error:
            reason = str(error)
            if list(self._names.values()).count(name) > 1:
                reason = (
                    f"several speakers are named {name}. Give each a name of its own in the Audio "
                    f"MIDI Setup of macOS ({error})."
                )
            msg = f"Cannot record what {device.name} plays: {reason}"
            raise OSError(msg) from error
        stream = OwnedStream(
            active=lambda: (
                session.is_recording and not session.capture_failed and not unusable.is_set()
            ),
            shut=(session.close,),
        )
        _start(session, stream, device.name, self._start_timeout_s)
        return stream


def _start(
    session: catap.RecordingSession, stream: OwnedStream, name: str, timeout_s: float
) -> None:
    done, abandoned, lock = threading.Event(), threading.Event(), threading.Lock()
    failure: list[str] = []

    def run() -> None:
        try:
            session.start()
        except Exception as error:
            logger.exception("The Core Audio tap for %s did not start", name)
            failure.append(str(error))
        with lock:
            if abandoned.is_set() and not failure:
                stream.close()
            done.set()

    threading.Thread(target=run, name=f"tap-start:{name}", daemon=True).start()
    done.wait(timeout_s)
    with lock:
        if not done.is_set():
            abandoned.set()
            msg = (
                f"macOS did not let PyScribe record what {name} plays within "
                f"{timeout_s:.0f} s. {PERMISSION_HELP}"
            )
            raise OSError(msg)
    if failure:
        msg = f"Cannot record what {name} plays: {failure[0]}"
        raise OSError(msg)
