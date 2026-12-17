import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from pyscribe.domain.file_names import RECOGNITION_FILE
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import AudioStamp, Recognition, Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.storage.runs import RunFolders

logger = logging.getLogger(__name__)


def _stamps(run_dir: Path, info: RunInfo) -> tuple[AudioStamp, ...]:
    stamps: list[AudioStamp] = []
    for track in info.tracks:
        stat = (run_dir / track.file).stat()
        stamps.append(AudioStamp(file=track.file, size=stat.st_size, modified_ns=stat.st_mtime_ns))
    return tuple(stamps)


def _read(run_dir: Path) -> Recognition | None:
    path = run_dir / RECOGNITION_FILE
    try:
        return Recognition.model_validate_json(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, ValidationError):
        # Kept words only spare time: without them the job transcribes the recording again.
        logger.warning("Passing over %s, which cannot be read", path, exc_info=True)
        return None


def kept_words(
    run_dir: Path, info: RunInfo, options: TranscriptionOptions
) -> tuple[Word, ...] | None:
    kept = _read(run_dir)
    if kept is None:
        return None
    try:
        audio = _stamps(run_dir, info)
    except OSError:
        return None  # audio that cannot be read is the engine's to report
    used = (options.model, options.language, audio, info.cuts)
    if (kept.model, kept.language, kept.audio, kept.cuts) != used:
        return None
    return kept.words


class Recognitions:
    def __init__(self, folders: RunFolders) -> None:
        self._folders = folders

    def save(
        self, run_id: str, info: RunInfo, options: TranscriptionOptions, words: Sequence[Word]
    ) -> None:
        audio = _stamps(self._folders.run_dir(run_id), info)
        recognition = Recognition(
            model=options.model,
            language=options.language,
            audio=audio,
            words=tuple(words),
            cuts=info.cuts,
        )
        self._folders.write(run_id, RECOGNITION_FILE, recognition.model_dump_json())

    def forget(self, run_id: str) -> None:
        (self._folders.run_dir(run_id) / RECOGNITION_FILE).unlink(missing_ok=True)
