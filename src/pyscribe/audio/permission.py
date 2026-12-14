import importlib
import sys
from enum import Enum
from typing import Protocol


class Access(Enum):
    GRANTED = "granted"
    NOT_ASKED = "not asked"
    DENIED = "denied"


class MicrophonePermission(Protocol):
    @property
    def app(self) -> str: ...

    @property
    def settings_page(self) -> str: ...

    def access(self) -> Access: ...

    def ask(self) -> None: ...


def default_microphone_permission(platform: str = sys.platform) -> MicrophonePermission | None:
    if platform != "darwin":
        return None
    # Imported here: the library it needs exists on macOS alone.
    module = importlib.import_module("pyscribe.audio.macos_permission")
    permission: MicrophonePermission = module.MacMicrophonePermission()
    return permission
