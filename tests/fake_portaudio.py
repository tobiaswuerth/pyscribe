"""PortAudio as the fake audio libraries model it, and PyAudioWPatch's handle on it.

Devices and stream callbacks are as PyAudioWPatch and sounddevice describe them. Windows and macOS
can set a device up again while PortAudio runs, as a call app does with a headset; only a PortAudio
started since then can open it (`SetUpAgain`). `FakePyAudio` is one start of PortAudio through
PyAudioWPatch, with its streams; the world a test sets up around it is
`fake_audio_libs.FakePyAudioWorld`.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from fake_audio_libs import FakePyAudioWorld

WASAPI_HOST_API = 3
DeviceInfo = dict[str, str | int | float]
PaCallback = Callable[[bytes | None, int, object, int], object]
SdCallback = Callable[[npt.NDArray[np.float32], int, object, object], object]


def wasapi_device(
    name: str,
    *,
    inputs: int = 2,
    rate: float = 48_000.0,
    loopback: bool = False,
    host_api: int = WASAPI_HOST_API,
) -> DeviceInfo:
    info: DeviceInfo = {
        "name": name,
        "hostApi": host_api,
        "maxInputChannels": inputs,
        "defaultSampleRate": rate,
    }
    if loopback:
        info["isLoopbackDevice"] = True
    return info


def sd_device(
    name: str, *, inputs: int = 2, outputs: int = 0, rate: float = 44_100.0
) -> DeviceInfo:
    return {
        "name": name,
        "max_input_channels": inputs,
        "max_output_channels": outputs,
        "default_samplerate": rate,
    }


class _NativeStream(Protocol):
    device: str
    running: bool


class SetUpAgain[S: _NativeStream]:
    def __init__(self) -> None:
        self.setups: dict[str, int] = {}
        self.streams: list[S] = []

    def set_up_again(self, name: str) -> None:
        self.setups[name] = self.setups.get(name, 0) + 1
        for stream in self.streams:
            if stream.device == name:
                stream.running = False


UNANTICIPATED_HOST_ERROR = (-9999, "Unanticipated host error")
"""What PortAudio says when asked to open a device with a handle Windows no longer honours."""


class FakePaStream:
    def __init__(self, callback: PaCallback, *, device: str, fail_stop: bool = False) -> None:
        self.callback = callback
        self.device = device
        self.running = True
        self.closed = False
        self.fail_stop = fail_stop
        self.calls: list[str] = []

    def is_active(self) -> bool:
        if self.closed:
            raise OSError(-9988, "Stream closed")
        return self.running

    def stop_stream(self) -> None:
        self.calls.append("stop")
        self.running = False
        if self.fail_stop:
            msg = "host error"
            raise OSError(msg)

    def close(self) -> None:
        if self.closed:
            raise KeyError(self)  # PyAudio forgets a stream it closed, so closing it again fails
        self.calls.append("close")
        self.closed = True
        self.running = False


class FakePyAudio:
    def __init__(self, world: "FakePyAudioWorld") -> None:
        self._world = world
        self._devices = list(world.devices)
        self._setups = dict(world.setups)
        self._streams: list[FakePaStream] = []
        self.terminated = False

    def terminate(self) -> None:
        assert all(s.closed for s in self._streams), "PortAudio was stopped under open streams"
        self.terminated = True
        if self._world.terminate_error is not None:
            raise self._world.terminate_error

    def get_host_api_info_by_type(self, host_api_type: int) -> dict[str, int]:
        assert host_api_type == self._world.module.paWASAPI
        return {"index": WASAPI_HOST_API}

    def get_device_count(self) -> int:
        if self._world.error is not None:
            raise self._world.error
        return len(self._devices)

    def get_device_info_by_index(self, device_index: int) -> DeviceInfo:
        return self._devices[device_index]

    def open(self, *, stream_callback: PaCallback, **kwargs: object) -> FakePaStream:
        assert not self.terminated
        index = kwargs["input_device_index"]
        assert isinstance(index, int)
        name = str(self._devices[index]["name"])
        if self._world.setups.get(name, 0) != self._setups.get(name, 0) or not any(
            d["name"] == name for d in self._world.devices
        ):
            raise OSError(*UNANTICIPATED_HOST_ERROR)
        if name in self._world.refused:
            raise OSError(*UNANTICIPATED_HOST_ERROR)
        stream = FakePaStream(stream_callback, device=name, fail_stop=self._world.fail_stop)
        self._streams.append(stream)
        self._world.opened.append(kwargs)
        self._world.streams.append(stream)
        return stream
