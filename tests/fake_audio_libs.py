# Each adapter imports its library at module level; `load_adapter` puts a fake in `sys.modules`
# and imports the adapter afresh.

import importlib
import sys
import threading
from collections.abc import Callable
from types import ModuleType
from typing import Self, override

import numpy as np
import numpy.typing as npt
import pytest
from fake_portaudio import DeviceInfo, FakePaStream, FakePyAudio, SdCallback, SetUpAgain
from fakes import make_device
from hang_guards import wait_released

from pyscribe.audio.backend import AudioBackend, InputStream

_ADAPTER_MODULES = tuple(
    f"pyscribe.audio.{name}" for name in ("wasapi", "portaudio", "coretap", "macos", "pulse")
)


def load_adapter(
    monkeypatch: pytest.MonkeyPatch, name: str, libraries: dict[str, ModuleType]
) -> ModuleType:
    for library_name, library in libraries.items():
        monkeypatch.setitem(sys.modules, library_name, library)
    for module in _ADAPTER_MODULES:
        # Setting then deleting makes the undo remove a module that was not imported before.
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
        monkeypatch.delitem(sys.modules, module)
    return importlib.import_module(f"pyscribe.audio.{name}")


def build_backend(
    monkeypatch: pytest.MonkeyPatch,
    module: str,
    class_name: str,
    libraries: dict[str, ModuleType],
    *args: object,
) -> AudioBackend:
    backend: AudioBackend = getattr(load_adapter(monkeypatch, module, libraries), class_name)(*args)
    return backend


def is_active(stream: InputStream) -> bool:
    """`stream.active` read afresh, so a type checker does not narrow it across a close()."""
    return stream.active


def assert_unplugged_device_is_refused(backend: AudioBackend) -> None:
    with pytest.raises(OSError, match=r"^Audio device 'Gone Mic' is no longer available\. Refresh"):
        backend.open_stream(make_device("Gone Mic"), lambda *_: None)


def one_hot(channels: int, channel: int, signal: npt.ArrayLike) -> npt.NDArray[np.float32]:
    values = np.asarray(signal)
    frames = np.zeros((len(values), channels), dtype=np.float32)
    frames[:, channel] = values
    return frames


STEREO = np.array([[0.5, 0.5], [0.25, 0.25]], dtype=np.float32)


def library(name: str, **attributes: object) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


class FakePyAudioWorld(SetUpAgain[FakePaStream]):
    def __init__(self, devices: list[DeviceInfo]) -> None:
        super().__init__()
        self.devices = devices
        self.refused: set[str] = set()
        self.instances: list[FakePyAudio] = []
        self.opened: list[dict[str, object]] = []
        self.fail_stop = False
        self.error: Exception | None = None
        self.start_error: Exception | None = None
        self.terminate_error: Exception | None = None
        self.starting = threading.Event()
        self.may_start = threading.Event()
        self.may_start.set()
        self.module = library(
            "pyaudiowpatch", paWASAPI=7, paFloat32=1, paContinue=0, PyAudio=self._new
        )

    def unplug(self, name: str) -> DeviceInfo:
        # A KVM switch turned to another computer takes a device away.
        (gone,) = (d for d in self.devices if d["name"] == name)
        self.devices.remove(gone)
        self.set_up_again(name)
        return gone

    def plug(self, device: DeviceInfo) -> None:
        self.devices.append(device)
        self.set_up_again(str(device["name"]))

    def current(self, name: str) -> FakePaStream:
        (stream,) = (s for s in self.streams if s.device == name and not s.closed)
        return stream

    def _new(self) -> FakePyAudio:
        self.starting.set()
        wait_released(self.may_start, "the test never let PortAudio start")
        if self.start_error is not None:
            raise self.start_error
        audio = FakePyAudio(self)
        self.instances.append(audio)
        return audio


class PortAudioError(Exception):
    pass


class FakeSdStream:
    def __init__(
        self, world: "FakeSoundDeviceWorld", callback: SdCallback, **kwargs: object
    ) -> None:
        if world.fail_open:
            msg = "no such device"
            raise PortAudioError(msg)
        index = kwargs["device"]
        assert isinstance(index, int)
        self.device = str(world.view[index]["name"])
        if world.setups.get(self.device, 0) != world.view_setups.get(self.device, 0):
            msg = "Unanticipated host error"
            raise PortAudioError(msg)
        self.callback = callback
        self.kwargs = kwargs
        self._world = world
        self.running = False
        self.closed_with: list[bool] = []

    @property
    def active(self) -> bool:
        if self._world.fail_active:
            msg = "Internal PortAudio error"
            raise PortAudioError(msg)
        return self.running

    def start(self) -> None:
        if self._world.fail_start:
            msg = "cannot start"
            raise PortAudioError(msg)
        self.running = True

    def close(self, *, ignore_errors: bool = True) -> None:
        self.closed_with.append(ignore_errors)
        self.running = False
        if self._world.fail_close:
            msg = "cannot close"
            raise PortAudioError(msg)


class FakeSoundDeviceWorld(SetUpAgain[FakeSdStream]):
    def __init__(self, devices: list[DeviceInfo]) -> None:
        super().__init__()
        self.devices = devices
        self.view = list(devices)
        self.view_setups: dict[str, int] = {}
        self.initialized = True
        """sounddevice starts PortAudio when it is imported."""
        self.init_error: Exception | None = None
        self.fail_open = False
        self.fail_start = False
        self.fail_active = False
        self.fail_close = False
        self.error: Exception | None = None
        self.calls: list[str] = []
        self.module = library(
            "sounddevice",
            PortAudioError=PortAudioError,
            InputStream=self._stream,
            query_devices=self._query,
            _terminate=self._terminate,
            _initialize=self._initialize,
        )

    def current(self, name: str) -> FakeSdStream:
        (stream,) = (s for s in self.streams if s.device == name and not s.closed_with)
        return stream

    def _terminate(self) -> None:
        assert all(s.closed_with for s in self.streams), "PortAudio was stopped under open streams"
        if not self.initialized:
            msg = "PortAudio not initialized"
            raise PortAudioError(msg)
        self.initialized = False
        self.calls.append("terminate")

    def _initialize(self) -> None:
        if self.init_error is not None:
            raise self.init_error
        self.initialized = True
        self.view, self.view_setups = list(self.devices), dict(self.setups)
        self.calls.append("initialize")

    def _query(self) -> list[DeviceInfo]:
        if self.error is not None:
            raise self.error
        return self.view

    def _stream(self, *, callback: SdCallback, **kwargs: object) -> FakeSdStream:
        stream = FakeSdStream(self, callback, **kwargs)
        self.streams.append(stream)
        return stream


class FakeTapFormat:
    def __init__(
        self,
        *,
        rate: float = 48_000.0,
        channels: int = 2,
        bits: int = 32,
        is_float: bool = True,
    ) -> None:
        self.sample_rate = rate
        self.num_channels = channels
        self.bits_per_sample = bits
        self.is_float = is_float

    @override
    def __str__(self) -> str:
        return f"{self.sample_rate:g} Hz {self.bits_per_sample} bit"


class FakeTapBuffer:
    def __init__(self, samples: npt.NDArray[np.float32], fmt: FakeTapFormat) -> None:
        self.data = samples.astype(np.float32).tobytes()
        self.frame_count = len(samples)
        self.format = fmt


class FakeTapSession:
    def __init__(self, world: "FakeCatapWorld", on_buffer: Callable[[FakeTapBuffer], None]) -> None:
        self.on_buffer = on_buffer
        self.recording = False
        self.capture_failed = False
        self.close_calls = 0
        self._world = world

    @property
    def is_recording(self) -> bool:
        if self._world.fail_active:
            msg = "tap vanished"
            raise RuntimeError(msg)
        return self.recording

    def start(self) -> None:
        wait_released(self._world.start_gate, "the test never let start() finish")
        if self._world.fail_start:
            msg = "permission denied"
            raise RuntimeError(msg)
        self.recording = True

    def close(self) -> None:
        self.close_calls += 1
        if self._world.fail_close:
            msg = "tap vanished"
            raise RuntimeError(msg)


class FakeCatapWorld:
    def __init__(self) -> None:
        self.start_gate = threading.Event()
        """Clear it to hold start() the way an unanswered macOS permission prompt does."""
        self.start_gate.set()
        self.fail_start = False
        self.fail_active = False
        self.fail_close = False
        self.fail_record = False
        self.sessions: list[FakeTapSession] = []
        self.recorded: list[str] = []
        self.module = library(
            "catap",
            record_device=self._record_device,
            RecordingSession=FakeTapSession,
            AudioBuffer=FakeTapBuffer,
        )

    def _record_device(
        self, device: str, *, on_buffer: Callable[[FakeTapBuffer], None]
    ) -> FakeTapSession:
        if self.fail_record:
            msg = "no such device"
            raise RuntimeError(msg)
        self.recorded.append(device)
        session = FakeTapSession(self, on_buffer)
        self.sessions.append(session)
        return session


class FakeRecorder:
    def __init__(self, source: "FakeSource", channels: int) -> None:
        self._source = source
        self._channels = channels

    def __enter__(self) -> Self:
        self._source.entered.set()
        wait_released(self._source.gate, "the test never let the sound server answer")
        if self._source.fail_open:
            msg = "pulse connection refused"
            raise RuntimeError(msg)
        return self

    def __exit__(self, *_exc: object) -> None:
        self._source.left.set()

    def record(self, numframes: int) -> npt.NDArray[np.float32]:
        wait_released(self._source.gate, "the test never let the sound server answer")
        if self._source.fail_read:
            msg = "pulse connection lost"
            raise RuntimeError(msg)
        self._source.record_calls.append(numframes)
        hot = self._source.hot_channel
        if hot is None:
            return np.full((numframes, self._channels), self._source.level, dtype=np.float32)
        return one_hot(self._channels, hot, np.full(numframes, self._source.level))


class FakeSource:
    def __init__(self, name: str, *, channels: int = 2, isloopback: bool = False) -> None:
        self.name = name
        self.channels = channels
        self.isloopback = isloopback
        self.level = 0.5
        self.fail_open = False
        self.fail_read = False
        self.hot_channel: int | None = None
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.left = threading.Event()
        self.record_calls: list[int] = []
        self.recorder_args: dict[str, int] = {}

    def recorder(self, samplerate: int, channels: int, blocksize: int) -> FakeRecorder:
        self.recorder_args = {
            "samplerate": samplerate,
            "channels": channels,
            "blocksize": blocksize,
        }
        return FakeRecorder(self, channels)


class SoundServer:
    def __init__(self, sources: list[FakeSource]) -> None:
        self.sources = sources
        self.error: Exception | None = None
        """SoundCard raises from a scan while the sound server restarts."""
        self.module = library("soundcard", all_microphones=self._all_microphones)

    def _all_microphones(self, *, include_loopback: bool = False) -> list[FakeSource]:
        assert include_loopback
        if self.error is not None:
            raise self.error
        return self.sources


def soundcard_module(sources: list[FakeSource]) -> ModuleType:
    return SoundServer(sources).module
