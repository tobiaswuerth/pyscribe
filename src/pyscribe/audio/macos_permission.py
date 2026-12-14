# macOS asks once whether the app PyScribe was started from may use the microphones. Until it may,
# every microphone records silence; after "Don't Allow", only System Settings changes that.

import logging
import os
from collections.abc import Mapping
from importlib import import_module
from types import ModuleType

from pyscribe.audio.permission import Access

PRIVACY_SETTINGS = "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
SOME_APP = "the app PyScribe was started from"
TERMINALS = {
    "Apple_Terminal": "Terminal",
    "iTerm.app": "iTerm",
    "vscode": "Visual Studio Code",
    "WarpTerminal": "Warp",
    "ghostty": "Ghostty",
}
_ANSWERS = {0: Access.NOT_ASKED, 1: Access.DENIED, 2: Access.DENIED, 3: Access.GRANTED}
"""AVAuthorizationStatus: not determined, restricted (by a device profile), denied, authorized."""
logger = logging.getLogger(__name__)


def _answered(granted: object) -> None:
    logger.info("macOS says the microphones are %s", "allowed" if granted else "not allowed")


class MacMicrophonePermission:
    def __init__(
        self,
        *,
        foundation: ModuleType | None = None,
        environ: Mapping[str, str] = os.environ,
    ) -> None:
        self._foundation = foundation or import_module("AVFoundation")
        self.app = TERMINALS.get(environ.get("TERM_PROGRAM", ""), SOME_APP)
        self.settings_page = PRIVACY_SETTINGS

    def access(self) -> Access:
        foundation = self._foundation
        status: int = foundation.AVCaptureDevice.authorizationStatusForMediaType_(
            foundation.AVMediaTypeAudio
        )
        return _ANSWERS[status]

    def ask(self) -> None:
        foundation = self._foundation
        foundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            foundation.AVMediaTypeAudio, _answered
        )
