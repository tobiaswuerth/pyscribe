import re
import unicodedata
from pathlib import PurePosixPath

INFO_FILE = "recording.json"
STATUS_FILE = "transcription.json"
TRANSCRIPT_JSON = "transcript.json"
TRANSCRIPT_TXT = "transcript.txt"
NOTES_FILE = "notes.json"
"""Title, summary and whether it is archived; written by the app only, never by the recorder."""
RECOGNITION_FILE = "recognition.json"
WAVE_FILE = "waveform.json"
MAX_NAME_BYTES = 255
"""What ext4 and APFS hold; NTFS holds 255 UTF-16 units, never more than the UTF-8 bytes."""
_OWN_FILES = frozenset(
    name.casefold()
    for name in (
        INFO_FILE,
        NOTES_FILE,
        STATUS_FILE,
        TRANSCRIPT_JSON,
        TRANSCRIPT_TXT,
        RECOGNITION_FILE,
        WAVE_FILE,
    )
)
_PORTABLE_NAME = re.compile(r'[^<>:"/\\|?*\x00-\x1f]*[^<>:"/\\|?*\x00-\x1f. ]')
_DEVICE_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
    + [f"{port}{n}" for port in ("COM", "LPT") for n in [*range(10), "¹", "²", "³"]]
)


def caseless(name: str) -> str:
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _portable(name: str) -> bool:
    # Windows writes `a.json.` and `a.json::$DATA` into `a.json`, and `nul.flac` to no file; an
    # invisible control or format character (such as a right-to-left mark) disguises a name.
    try:
        size = len(name.encode("utf-8"))
    except UnicodeEncodeError:  # a lone surrogate, which no file system stores
        return False
    return (
        size <= MAX_NAME_BYTES
        and _PORTABLE_NAME.fullmatch(name) is not None
        and name.split(".", maxsplit=1)[0].rstrip(" ").upper() not in _DEVICE_NAMES
        and not any(unicodedata.category(c).startswith("C") for c in name)
    )


def track_name_problem(name: str) -> str | None:
    if PurePosixPath(name).name != name or name in {".", ".."} or "\\" in name:
        return f"Track file name {name!r} must be a plain file name, without folders."
    if name.casefold() in _OWN_FILES:
        return f"Track file name {name!r} is reserved for the recording's own files; rename it."
    if not _portable(name):
        return f"Track file name {name!r} cannot be stored on every system; rename it."
    return None
