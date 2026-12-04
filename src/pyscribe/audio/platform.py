"""The audio backend of the operating system PyScribe runs on.

Adapters are imported only here and only for this OS: each needs a library that exists on its OS
alone, and SoundCard connects to the sound server as soon as it is imported.
"""

import importlib
import sys
from typing import TYPE_CHECKING

from pyscribe.audio.backend import AudioBackend

if TYPE_CHECKING:
    from collections.abc import Callable

ADAPTERS = {
    "win32": ("pyscribe.audio.wasapi", "WasapiBackend"),
    "darwin": ("pyscribe.audio.portaudio", "PortAudioBackend"),
    "linux": ("pyscribe.audio.pulse", "PulseBackend"),
}
"""Backend class per `sys.platform`, as (module, class name)."""


def default_backend(platform: str = sys.platform) -> AudioBackend:
    if platform not in ADAPTERS:
        msg = f"PyScribe records audio on Windows, macOS and Linux, not on {platform!r}."
        raise OSError(msg)
    module, name = ADAPTERS[platform]
    create: Callable[[], AudioBackend] = getattr(importlib.import_module(module), name)
    return create()
