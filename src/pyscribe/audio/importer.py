"""Bringing existing audio files in as runs, and repairing runs a crash left mid-recording."""

import logging
import shutil
from datetime import datetime
from pathlib import Path

from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.engine.audio_io import AudioDecodeError, decoded_duration, probe
from pyscribe.storage.runs import RunStore

logger = logging.getLogger(__name__)


def import_audio(store: RunStore, source: Path, created: datetime) -> RunInfo:
    """Copy `source` into a new run folder. Raises AudioDecodeError for files without audio."""
    duration, rate = probe(source)
    if duration <= 0:
        msg = f"{source.name} contains no audio."
        raise AudioDecodeError(msg)
    run_id, path = store.create_run_dir(created)
    file = f"01-audio{source.suffix.lower()}"
    try:
        staging = path / f".{file}.partial"
        shutil.copyfile(source, staging)
        staging.replace(path / file)
        info = RunInfo(
            id=run_id,
            created=created,
            duration_s=duration,
            state=RecordingState.COMPLETE,
            tracks=(
                TrackInfo(
                    file=file,
                    label=track_labels([TrackKind.FILE])[0],
                    kind=TrackKind.FILE,
                    device_name=source.name,
                    sample_rate=rate,
                ),
            ),
            source="import",
        )
        store.save_info(info)
    except BaseException:
        # Without recording.json the folder is unlisted, and holds a copy of the whole audio.
        shutil.rmtree(path, ignore_errors=True)
        raise
    return info


def recover_interrupted(store: RunStore) -> list[str]:
    """Mark runs a crash left "recording" as interrupted, with the duration actually written."""
    recovered = []
    for entry in store.list_runs():
        info = entry.info
        if info is None or info.state is not RecordingState.RECORDING:
            continue
        run_dir = store.run_dir(info.id)
        durations = [
            _playable_seconds(run_dir / t.file) for t in info.tracks if (run_dir / t.file).exists()
        ]
        store.save_info(
            info.model_copy(
                update={
                    "state": RecordingState.INTERRUPTED,
                    "duration_s": max(durations, default=0),
                }
            )
        )
        recovered.append(info.id)
    return recovered


def _playable_seconds(path: Path) -> float:
    """Seconds of audio that can be decoded; a file cut off inside its header has none."""
    try:
        return decoded_duration(path)
    except AudioDecodeError as error:
        logger.warning("No audio can be recovered from %s: %s", path, error)
        return 0.0
