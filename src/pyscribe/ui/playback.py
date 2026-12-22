import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.storage.runs import RunStoreError
from pyscribe.ui.control.playback import Playback

PLAYBACK_PATH = "/playback/{run_id}"
MP3 = "audio/mpeg"
_RANGE = re.compile(r"bytes=(\d{0,18})-(\d{0,18})")
"""One range; at most 18 digits, which no audio reaches and int() reads in an instant."""
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Reply:
    status: int
    body: bytes
    headers: dict[str, str]


type Answer = Callable[[str, str | None], Reply]


def playback_reply(playback: Playback) -> Answer:
    def reply(run_id: str, range_header: str | None) -> Reply:
        try:
            audio = playback.mp3(run_id)
        except (RunStoreError, OSError, AudioDecodeError) as error:
            logger.warning("Nothing to play for %r: %s", run_id, error)
            return Reply(404, b"", {})
        return audio_reply(audio, range_header)

    return reply


def audio_reply(audio: bytes, range_header: str | None) -> Reply:
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-store", "Content-Type": MP3}
    match = _RANGE.fullmatch(range_header.strip()) if range_header else None
    if match is None or match.groups() == ("", ""):
        return Reply(200, audio, headers)
    first, last = match.groups()
    if first and last and int(last) < int(first):
        return Reply(200, audio, headers)
    size = len(audio)
    if first:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
    else:
        start, end = max(size - int(last), 0), size - 1
    if start > end:
        return Reply(416, b"", headers | {"Content-Range": f"bytes */{size}"})
    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return Reply(206, audio[start : end + 1], headers)
