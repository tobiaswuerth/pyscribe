"""Desktop features the page needs, behind interfaces so tests can replace them."""

from pathlib import Path
from typing import Protocol

AUDIO_FILE_TYPES = (
    "Audio and video (*.wav;*.flac;*.mp3;*.m4a;*.aac;*.ogg;*.opus;*.wma;*.mp4;*.mkv;*.webm;*.mov)",
    "All files (*.*)",
)


class Dialogs(Protocol):
    async def pick_folder(self, start: Path) -> Path | None: ...

    async def pick_audio_file(self) -> Path | None: ...


class Clipboard(Protocol):
    def copy(self, text: str) -> None: ...
