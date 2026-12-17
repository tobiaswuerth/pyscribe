import logging
from pathlib import Path

from pyscribe.audio.export import export_rate, write_mix
from pyscribe.domain.cuts import within
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import audio_file_name, format_created
from pyscribe.storage.atomic import write_atomic
from pyscribe.ui.control.notes import free_path
from pyscribe.ui.control.runs import RunReader, readable_info
from pyscribe.ui.control.services import Services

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
        title = self._reader.notes(run_id).title or format_created(info.created)
        cuts = within(info.cuts, info.duration_s)
        with self._s.store.audio.reading(run_id) as paths:
            if not paths:
                msg = f"The audio of {run_id} is deleted."
                raise FileNotFoundError(msg)
            path = free_path(folder, audio_file_name(title, info.created))
            write_atomic(
                path,
                lambda out: write_mix(
                    paths,
                    cuts,
                    out,
                    rate=export_rate(info.tracks),
                    skipped=lambda track, error: logger.warning("Not saved: %s (%s)", track, error),
                ),
            )
        return path
