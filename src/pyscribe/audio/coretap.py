"""macOS speakers through Core Audio process taps (catap; macOS 14.2 or later).

A tap reads what a device plays without changing its output. macOS asks once for the "System
Audio Recording" permission (granted to the terminal when started from one) while the tap starts;
until it is answered the start blocks, so PyScribe gives up after START_TIMEOUT_S with the fix.
"""

import logging
import threading

import catap
import numpy as np
import sounddevice as sd

from pyscribe.audio.backend import Block, BlockCallback, Clock, MonotonicClock, device_errors
from pyscribe.audio.mixdown import downmix
from pyscribe.audio.resample import LinearResampler
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id

_FLOAT32_BITS = 32
START_TIMEOUT_S = 10.0
PERMISSION_HELP = (
    "Allow PyScribe (or the terminal that started it) under System Settings > Privacy & Security "
    "> Screen & System Audio Recording, then try again."
)
logger = logging.getLogger(__name__)


class TapStream:
    def __init__(
        self, session: catap.RecordingSession, unusable: threading.Event | None = None
    ) -> None:
        self._session = session
        self._unusable = unusable or threading.Event()
        """Set when the tap delivers a format it cannot be recorded in; it is then reopened."""
        self._closed = False

    @property
    def active(self) -> bool:
        return (
            not self._closed
            and self._session.is_recording
            and not self._session.capture_failed
            and not self._unusable.is_set()
        )

    def close(self) -> None:
        """Destroy the tap. Never raises, so stopping a recording always finishes."""
        if self._closed:
            return
        self._closed = True
        try:
            self._session.close()
        except Exception:
            logger.exception("Core Audio tap did not close cleanly")


class _RateAdapter:
    """Convert what a tap delivers to the rate of the track.

    That is the rate listed when the recording opened the device. The listing is cached and a
    device can change rate meanwhile (output switched to 44.1 kHz, AirPods in a call), so the
    track's rate cannot be taken from it again.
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
    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock or MonotonicClock()

    def list_devices(self) -> list[AudioDevice]:
        """Output devices as Core Audio names them; their nominal rate is the tap's rate."""
        found: list[AudioDevice] = []
        with device_errors("Cannot list the audio devices"):
            for info in sd.query_devices():
                channels = int(info["max_output_channels"])
                if channels < 1:
                    continue
                name = str(info["name"])
                found.append(
                    AudioDevice(
                        id=device_id(DeviceKind.OUTPUT, name),
                        name=name,
                        kind=DeviceKind.OUTPUT,
                        sample_rate=int(info["default_samplerate"]),
                        channels=channels,
                    )
                )
        return found

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> TapStream:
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

        try:
            session = catap.record_device(device.name, on_buffer=on_buffer)
        except Exception as error:
            msg = f"Cannot record what {device.name} plays: {error}"
            raise OSError(msg) from error
        _start(session, device.name)
        return TapStream(session, unusable)


def _start(session: catap.RecordingSession, name: str) -> None:
    """Start the tap, or give up after START_TIMEOUT_S and close it whenever it does start."""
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
                TapStream(session).close()
            done.set()

    threading.Thread(target=run, name=f"tap-start:{name}", daemon=True).start()
    done.wait(START_TIMEOUT_S)
    with lock:
        if not done.is_set():
            abandoned.set()
            msg = (
                f"macOS did not let PyScribe record what {name} plays within "
                f"{START_TIMEOUT_S:.0f} s. {PERMISSION_HELP}"
            )
            raise OSError(msg)
    if failure:
        msg = f"Cannot record what {name} plays: {failure[0]}"
        raise OSError(msg)
