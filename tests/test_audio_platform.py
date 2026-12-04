import importlib.util

import pytest

from pyscribe.audio.platform import ADAPTERS, default_backend


def test_every_supported_os_has_an_audio_adapter() -> None:
    assert set(ADAPTERS) == {"win32", "darwin", "linux"}
    for module, _ in ADAPTERS.values():
        assert importlib.util.find_spec(module) is not None, module


def test_an_unsupported_os_is_named_in_the_error() -> None:
    with pytest.raises(OSError, match=r"Windows, macOS and Linux, not on 'plan9'"):
        default_backend("plan9")
