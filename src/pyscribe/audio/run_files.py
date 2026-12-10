import logging
import re
import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import soundfile as sf

from pyscribe.audio.backend import Clock, InputStream, MonotonicClock
from pyscribe.audio.session import Inbox, Session, Track, TrackFile
from pyscribe.domain.devices import AudioDevice, DeviceKind
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.domain.timeline import Timeline
from pyscribe.storage.runs import RunStore

_TRACK_KIND = {DeviceKind.INPUT: TrackKind.INPUT, DeviceKind.OUTPUT: TrackKind.OUTPUT}
_FILE_KIND = {DeviceKind.INPUT: "mic", DeviceKind.OUTPUT: "system"}
logger = logging.getLogger(__name__)
type OpenTrack = Callable[[Path, int], TrackFile]


def open_flac(path: Path, sample_rate: int) -> TrackFile:
    return sf.SoundFile(
        path, mode="w", samplerate=sample_rate, channels=1, format="FLAC", subtype="PCM_16"
    )


class RunFiles:
    """Where and when a recording's files are made.

    A start that fails takes all of it away again, so it leaves nothing behind.
    """

    def __init__(
        self,
        store: RunStore,
        *,
        wall_clock: Callable[[], datetime],
        clock: Clock | None = None,
        open_track: OpenTrack = open_flac,
    ) -> None:
        self._store = store
        self._wall_clock = wall_clock
        self.clock: Clock = clock or MonotonicClock()
        self._open_track = open_track

    def create(self) -> Session:
        created, started = self._wall_clock(), self.clock.now()
        run_id, path = self._store.folders.create(created)
        return Session(run_id, path, created, Timeline(started_at=started))

    def add_track(
        self,
        session: Session,
        device: AudioDevice,
        stream: InputStream,
        inbox: Inbox,
        problem: str | None = None,
    ) -> Track:
        info = _track_info(session, device)
        now = self.clock.now()
        writer = self._open_track(session.path / info.file, device.sample_rate)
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
            duration_s=session.timeline.active_seconds(at=self.clock.now() if at is None else at),
            state=state,
            tracks=tuple(t.info for t in session.tracks),
        )
        self._store.save_info(info)
        return info

    def abort(self, session: Session) -> None:
        # Runs while the start's error propagates, so clean-up problems are logged instead of
        # replacing that error.
        for track in session.tracks:
            _close_or_log(track.stream.close, "Cannot close the stream of %s", track.device.name)
            _close_or_log(track.writer.close, "Cannot close %s", session.path / track.info.file)

        def log(_function: object, path: str, error: BaseException) -> None:
            logger.warning("Cannot remove %s: %s", path, error)

        shutil.rmtree(session.path, onexc=log)


def _close_or_log(close: Callable[[], None], failure: str, subject: object) -> None:
    try:
        close()
    except Exception:
        logger.exception(failure, subject)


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
    # A re-added device does not count twice.
    seen: dict[str, TrackKind] = {}
    for track in session.tracks:
        seen.setdefault(track.device.id, track.info.kind)
    return list(seen.values())


def _slug(name: str) -> str:
    slug = re.sub(r"[^\w]+", "-", name, flags=re.UNICODE).strip("-")
    return slug[:60] or "device"
