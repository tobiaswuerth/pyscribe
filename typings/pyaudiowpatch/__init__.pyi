# Minimal stubs for the parts of PyAudioWPatch that PyScribe uses (the package ships no types).
from collections.abc import Callable
from types import TracebackType
from typing import Self, TypedDict

paWASAPI: int
paFloat32: int
paInt16: int
paContinue: int

type _StreamCallback = Callable[
    [bytes | None, int, dict[str, float], int], tuple[bytes | None, int]
]

class _DeviceInfo(TypedDict):
    index: int
    name: str
    hostApi: int
    maxInputChannels: int
    maxOutputChannels: int
    defaultSampleRate: float
    isLoopbackDevice: bool

class _HostApiInfo(TypedDict):
    index: int
    type: int
    name: str
    deviceCount: int

class Stream:
    def is_active(self) -> bool: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...

class PyAudio:
    def __init__(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self, t: type[BaseException] | None, v: BaseException | None, tb: TracebackType | None
    ) -> None: ...
    def terminate(self) -> None: ...
    def get_device_count(self) -> int: ...
    def get_device_info_by_index(self, device_index: int) -> _DeviceInfo: ...
    def get_host_api_info_by_type(self, host_api_type: int) -> _HostApiInfo: ...
    def open(
        self,
        *,
        format: int,
        channels: int,
        rate: int,
        input: bool = ...,
        input_device_index: int | None = ...,
        frames_per_buffer: int = ...,
        stream_callback: _StreamCallback | None = ...,
    ) -> Stream: ...
