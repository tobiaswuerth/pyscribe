import logging

from pydantic import ValidationError

from pyscribe.domain.file_names import WAVE_FILE
from pyscribe.domain.transcript import AudioStamp
from pyscribe.domain.wave import StoredWave
from pyscribe.storage.runs import RunFolders, RunStoreError

logger = logging.getLogger(__name__)


class Waves:
    """A wave that is missing, damaged or of other audio is read from the audio again."""

    def __init__(self, folders: RunFolders) -> None:
        self._folders = folders

    def of(
        self, run_id: str, audio: tuple[AudioStamp, ...], *, per_second: int
    ) -> StoredWave | None:
        try:
            wave = StoredWave.model_validate_json(self._folders.read(run_id, WAVE_FILE))
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError, ValidationError):
            logger.warning("Passing over the wave of %s, which cannot be read", run_id)
            return None
        return wave if (wave.audio, wave.per_second) == (audio, per_second) else None

    def keep(self, run_id: str, wave: StoredWave) -> None:
        try:
            self._folders.write(run_id, {WAVE_FILE: wave.model_dump_json()})
        except (OSError, RunStoreError):
            logger.warning("Could not keep the wave of %s", run_id, exc_info=True)
