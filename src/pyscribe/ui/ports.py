"""Desktop features the page needs, behind interfaces so tests can replace them."""

from pathlib import Path
from typing import Protocol

AUDIO_FILE_TYPES = (
    (
        "Audio and video (*.wav;*.flac;*.mp3;*.m4a;*.aac;*.ogg;*.opus;*.wma;*.aif;*.aiff;"
        "*.mp4;*.m4v;*.mkv;*.webm;*.mov;*.avi;*.wmv;*.mpg;*.mpeg)"
    ),
    "All files (*.*)",
)


class Dialogs(Protocol):
    async def pick_folder(self, start: Path, title: str) -> Path | None:
        """Ask for a folder, starting in `start`; `title` says what it is for."""
        ...

    async def pick_audio_file(self) -> Path | None: ...


class Clipboard(Protocol):
    async def copy(self, text: str) -> bool:
        """Put the text on the clipboard; say whether the browser or the system allowed it."""
        ...
