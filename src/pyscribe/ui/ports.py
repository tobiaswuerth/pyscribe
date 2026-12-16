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
    async def pick_folder(self, start: Path, title: str) -> Path | None: ...

    async def pick_audio_file(self) -> Path | None: ...

    def show_folder(self, folder: Path) -> None: ...

    def open_page(self, url: str) -> None: ...


class Clipboard(Protocol):
    async def copy(self, text: str) -> bool: ...


class WindowPlacing(Protocol):
    def place(self, x: int, y: int, width: int, height: int) -> None: ...
