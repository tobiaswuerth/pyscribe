import logging
from pathlib import Path

from pydantic import ValidationError

from pyscribe.domain.transcript import Recognition
from pyscribe.storage.runs import RunFolders

RECOGNITION_FILE = "recognition.json"
logger = logging.getLogger(__name__)


def read_recognition(run_dir: Path) -> Recognition | None:
    path = run_dir / RECOGNITION_FILE
    try:
        return Recognition.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, ValidationError):
        # Kept words only spare time: without them the job transcribes the recording again.
        logger.warning("Passing over %s, which cannot be read", path, exc_info=True)
        return None


class Recognitions:
    def __init__(self, folders: RunFolders) -> None:
        self._folders = folders

    def save(self, run_id: str, recognition: Recognition) -> None:
        self._folders.write(run_id, RECOGNITION_FILE, recognition.model_dump_json())

    def forget(self, run_id: str) -> None:
        (self._folders.run_dir(run_id) / RECOGNITION_FILE).unlink(missing_ok=True)
