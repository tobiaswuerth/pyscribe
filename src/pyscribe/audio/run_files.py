"""The folder of a recording on disk: one FLAC file per track, and recording.json."""

import logging
import re
import shutil
from datetime import datetime

import soundfile as sf

from pyscribe.audio.backend import Clock, InputStream
from pyscribe.audio.session import Inbox, Session, Track
from pyscribe.domain.devices import AudioDevice, DeviceKind
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.domain.timeline import Timeline
from pyscribe.storage.runs import RunStore

_TRACK_KIND = {DeviceKind.INPUT: TrackKind.INPUT, DeviceKind.OUTPUT: TrackKind.OUTPUT}
_FILE_KIND = {DeviceKind.INPUT: "mic", DeviceKind.OUTPUT: "system"}
logger = logging.getLogger(__name__)


class RunFiles:
    """Creates a recording's folder and its track files, and saves what recording.json says.

    A start that fails takes all of it away again, so it leaves nothing behind.
    """

    def __init__(self, store: RunStore, clock: Clock) -> None:
        self._store = store
        self._clock = clock

    def create(self, created: datetime) -> Session:
        """Create the run folder, and the session that records into it from now on."""
        run_id, path = self._store.folders.create(created)
        return Session(run_id, path, created, Timeline(started_at=self._clock.now()))

    def add_track(
        self,
        session: Session,
        device: AudioDevice,
        stream: InputStream,
        inbox: Inbox,
        problem: str | None = None,
    ) -> Track:
        """Give the device a new track of the session, with a file of its own."""
        info = _track_info(session, device)
        writer = sf.SoundFile(
            session.path / info.file,
            mode="w",
            samplerate=device.sample_rate,
            channels=1,
            format="FLAC",
            subtype="PCM_16",
        )
        now = self._clock.now()
        inbox.heard_at = max(inbox.heard_at, now)
        track = Track(
            device, info, writer, inbox, stream, retried_at=now, problem=problem, last_sound=now
        )
        session.tracks.append(track)
        return track

    def save(self, session: Session, state: RecordingState, *, at: float | None = None) -> RunInfo:
        info = RunInfo(
            id=session.run_id,
            created=session.created,
            duration_s=session.timeline.active_seconds(at=self._clock.now() if at is None else at),
            state=state,
            tracks=tuple(t.info for t in session.tracks),
        )
        self._store.save_info(info)
        return info

    def abort(self, session: Session) -> None:
        """Undo a start that failed: close what was opened and remove the run folder.

        Runs while the start's error propagates, so clean-up problems are logged instead of
        replacing that error.
        """
        for track in session.tracks:
            track.stream.close()
            try:
                track.writer.close()
            except Exception:
                logger.exception("Cannot close %s", session.path / track.info.file)

        def log(_function: object, path: str, error: BaseException) -> None:
            logger.warning("Cannot remove %s: %s", path, error)

        shutil.rmtree(session.path, onexc=log)


def _track_info(session: Session, device: AudioDevice) -> TrackInfo:
    earlier = next((t.info.label for t in session.tracks if t.device.id == device.id), None)
    label = earlier or track_labels([*_unique_kinds(session), _TRACK_KIND[device.kind]])[-1]
    index = len(session.tracks) + 1
    file = f"{index:02d}-{_FILE_KIND[device.kind]}-{_slug(device.name)}.flac"
    return TrackInfo(
        file=file,
        label=label,
        kind=_TRACK_KIND[device.kind],
        device_name=device.name,
        sample_rate=device.sample_rate,
    )


def _unique_kinds(session: Session) -> list[TrackKind]:
    """Kinds of the distinct devices recorded so far, so a re-added device does not count twice."""
    seen: dict[str, TrackKind] = {}
    for track in session.tracks:
        seen.setdefault(track.device.id, track.info.kind)
    return list(seen.values())


def _slug(name: str) -> str:
    slug = re.sub(r"[^\w]+", "-", name, flags=re.UNICODE).strip("-")
    return slug[:60] or "device"
