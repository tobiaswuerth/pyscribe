import logging
import shutil
from datetime import datetime
from pathlib import Path

import av
import soundfile as sf
from av.stream import Disposition

from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.engine.audio_io import (
    SAMPLE_RATE,
    AudioDecodeError,
    decode_mono_16k,
    decoded_chunks,
    decoded_duration,
    finite,
    probe,
)
from pyscribe.storage.runs import RunStore, RunStoreError

logger = logging.getLogger(__name__)
MAX_EXTENSION = 16
"""Of a track named after the file it imports: a longer extension would make a name too long."""


def import_audio(store: RunStore, source: Path, created: datetime) -> RunInfo:
    # A video is stored as its sound alone (16 kHz FLAC, the rate the models use), because its
    # header duration is the picture's and only the sound is used.
    video = _has_picture(source)
    audio = finite(decode_mono_16k(source)) if video else None
    duration, rate = (len(audio) / SAMPLE_RATE, SAMPLE_RATE) if audio is not None else probe(source)
    if next(decoded_chunks(source), None) is None:
        msg = f"{source.name} contains no audio."
        raise AudioDecodeError(msg)
    run_id, path = store.folders.create(created)
    file = "01-audio.flac" if video else _track_file(source)
    try:
        staging = path / f".{file}.partial"
        if audio is None:
            shutil.copyfile(source, staging)
        else:
            sf.write(staging, audio, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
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


def _track_file(source: Path) -> str:
    # Letters and digits only: a trailing space or a `?` in the extension, which POSIX allows,
    # would make a name the remote worker refuses.
    extension = "".join(c for c in source.suffix.lower() if c.isalnum())[:MAX_EXTENSION]
    return f"01-audio.{extension}" if extension else "01-audio"


def _has_picture(path: Path) -> bool:
    # The cover art of an mp3 or m4a does not make it a video.
    try:
        with av.open(str(path)) as container:
            return any(
                not stream.disposition & Disposition.attached_pic
                for stream in container.streams.video
            )
    except av.FFmpegError as error:
        msg = f"Cannot read {path}: {error}"
        raise AudioDecodeError(msg) from error


def recover_interrupted(store: RunStore) -> list[str]:
    recovered = []
    for entry in store.listing.runs():
        info = entry.info
        if info is None or info.state is not RecordingState.RECORDING:
            continue
        run_dir = store.folders.run_dir(info.id)
        durations = [
            _playable_seconds(run_dir / t.file) for t in info.tracks if (run_dir / t.file).exists()
        ]
        found = {"state": RecordingState.INTERRUPTED, "duration_s": max(durations, default=0)}
        try:
            store.save_info(info.model_copy(update=found))
        except (OSError, RunStoreError) as error:  # the next start tries again
            logger.warning("Could not mark recording %s as interrupted: %s", info.id, error)
        else:
            recovered.append(info.id)
    return recovered


def _playable_seconds(path: Path) -> float:
    # A file cut off inside its header has no audio.
    try:
        return decoded_duration(path)
    except AudioDecodeError as error:
        logger.warning("No audio can be recovered from %s: %s", path, error)
        return 0.0
