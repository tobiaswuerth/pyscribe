import logging
from pathlib import Path

from pyscribe.audio.export import export_rate, write_mix
from pyscribe.domain.cuts import within
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import audio_file_name, format_created
from pyscribe.domain.runs import RecordingState
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.storage.atomic import write_atomic
from pyscribe.ui.control.notes import free_path
from pyscribe.ui.control.runs import RunReader, readable_info
from pyscribe.ui.control.services import Services

STILL_RECORDING = "Stop the recording before saving its audio."
logger = logging.getLogger(__name__)


class AudioExport:
    def __init__(self, services: Services, reader: RunReader) -> None:
        self._s = services
        self._reader = reader

    def save(self, run_id: str, folder: Path) -> Path:
        if not folder.is_dir():
            msg = f"The folder {folder} is gone. Choose it again, or another one."
            raise InvalidTransitionError(msg)
        info = readable_info(self._s.store, run_id)
        if info.state is RecordingState.RECORDING:
            raise InvalidTransitionError(STILL_RECORDING)
        title = self._reader.notes(run_id).title or format_created(info.created)
        cuts = within(info.cuts, info.duration_s)
        with self._s.store.audio.reading(run_id) as paths:
            if not paths:
                msg = f"The audio of {run_id} is deleted."
                raise FileNotFoundError(msg)
            path = free_path(folder, audio_file_name(title, info.created), _reserved)
            try:
                write_atomic(
                    path,
                    lambda out: write_mix(
                        paths, cuts, out, rate=export_rate(info.tracks), skipped=_not_saved
                    ),
                )
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return path


def _reserved(path: Path) -> bool:
    # Taken at once, so that a save beside it, or a file the user makes meanwhile, is not replaced.
    try:
        path.open("x").close()
    except FileExistsError:
        return False
    return True


def _not_saved(track: Path, error: AudioDecodeError) -> None:
    logger.warning("Not saved: %s (%s)", track, error)
