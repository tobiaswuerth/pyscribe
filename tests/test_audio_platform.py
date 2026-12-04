import importlib.util
import sys
import time
from types import ModuleType

import pytest
from fake_audio_libs import (
    FakeCatapWorld,
    FakePyAudioWorld,
    FakeSoundDeviceWorld,
    soundcard_module,
)

from pyscribe.audio.backend import MonotonicClock
from pyscribe.audio.platform import ADAPTERS, default_backend


def test_every_supported_os_has_an_audio_adapter() -> None:
    assert set(ADAPTERS) == {"win32", "darwin", "linux"}
    for module, _ in ADAPTERS.values():
        assert importlib.util.find_spec(module) is not None, module


def test_an_unsupported_os_is_named_in_the_error() -> None:
    with pytest.raises(OSError, match=r"Windows, macOS and Linux, not on 'plan9'"):
        default_backend("plan9")


@pytest.mark.parametrize(
    ("platform", "libraries", "backend_class"),
    [
        ("win32", {"pyaudiowpatch": FakePyAudioWorld([]).module}, "WasapiBackend"),
        (
            "darwin",
            {
                "sounddevice": FakeSoundDeviceWorld([]).module,
                "catap": FakeCatapWorld().module,
            },
            "MacBackend",
        ),
        ("linux", {"soundcard": soundcard_module([])}, "PulseBackend"),
    ],
)
def test_the_default_backend_is_the_adapter_of_the_operating_system(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    libraries: dict[str, ModuleType],
    backend_class: str,
) -> None:
    module, _ = ADAPTERS[platform]
    for name, library in libraries.items():
        monkeypatch.setitem(sys.modules, name, library)
    monkeypatch.setitem(sys.modules, module, ModuleType(module))
    monkeypatch.delitem(sys.modules, module)

    backend = default_backend(platform)

    assert type(backend).__name__ == backend_class
    assert backend.list_devices() == []


def test_the_clock_is_the_high_resolution_monotonic_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # time.monotonic ticks every 15.6 ms on Windows: too coarse to stamp 20 ms audio blocks.
    monkeypatch.setattr(time, "perf_counter", lambda: 123.5)
    monkeypatch.setattr(time, "monotonic", lambda: 7.0)

    assert MonotonicClock().now() == 123.5
