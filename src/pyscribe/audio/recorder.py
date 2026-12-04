"""Records any set of devices into one FLAC track each, all aligned on one clock.

Audio callbacks only enqueue blocks. `pump` (run every 50 ms by a background thread, or directly
by tests) writes them and pads silence by the clock, because loopback devices deliver nothing while
nothing plays. When a recording stops every track has the same length.
"""

import logging
import queue
import re
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from pyscribe.audio.backend import (
    RECONNECT_EVERY_S,
    AudioBackend,
    Block,
    Clock,
    InputStream,
    MonotonicClock,
)
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.domain.timeline import Timeline, expected_frames, silence_frames_needed
from pyscribe.storage.runs import RunStore

PUMP_INTERVAL_S = 0.05
GAP_TOLERANCE_S = 0.2
"""Shortfalls up to this are callback jitter; longer ones are filled with silence."""
LOST_AFTER_S = 2.0
"""A microphone delivers audio continuously, even in silence; no block for this long means it is
gone (unplugged, disabled). Loopback devices legitimately deliver nothing while nothing plays."""
_TRACK_KIND = {DeviceKind.INPUT: TrackKind.INPUT, DeviceKind.OUTPUT: TrackKind.OUTPUT}
_FILE_KIND = {DeviceKind.INPUT: "mic", DeviceKind.OUTPUT: "system"}
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecorderStatus:
    state: RecorderState
    run_id: str | None = None
    elapsed_s: float = 0.0
    devices: frozenset[str] = frozenset()
    lost: frozenset[str] = frozenset()
    error: str | None = None
    """Why the recording stopped capturing; it still has to be stopped to keep what was written."""


class _Writer(Protocol):
    def write(self, data: Block) -> None: ...

    def close(self) -> None: ...


@dataclass(slots=True)
class _Track:
    device: AudioDevice
    info: TrackInfo
    writer: _Writer
    blocks: "queue.SimpleQueue[tuple[Block, float]]"
    stream: InputStream
    heard_at: float
    """Monotonic time of the last block delivered (or of opening, before the first one)."""
    retried_at: float
    """Monotonic time of the last attempt to open the device (or of opening it)."""
    written: int = 0
    open: bool = True

    def lost(self, now: float) -> bool:
        if not self.stream.active:
            return True
        silent_too_long = now - self.heard_at > LOST_AFTER_S
        return self.device.kind is DeviceKind.INPUT and silent_too_long


@dataclass(slots=True)
class _Session:
    run_id: str
    path: Path
    created: datetime
    timeline: Timeline
    tracks: list[_Track] = field(default_factory=list[_Track])
    failure: str | None = None
    failed_at: float | None = None


class Recorder:
    def __init__(
        self,
        backend: AudioBackend,
        store: RunStore,
        *,
        clock: Clock | None = None,
        wall_clock: Callable[[], datetime],
        run_loop: bool = True,
    ) -> None:
        self._backend = backend
        self._store = store
        self._clock = clock or MonotonicClock()
        self._wall_clock = wall_clock
        self._run_loop = run_loop
        self._session: _Session | None = None
        self._lock = threading.RLock()
        self._stop_loop = threading.Event()
        self._loop: threading.Thread | None = None

    def status(self) -> RecorderStatus:
        with self._lock:
            session = self._session
            if session is None:
                return RecorderStatus(state=RecorderState.IDLE)
            open_tracks = [t for t in session.tracks if t.open]
            now = self._clock.now()
            capturing = session.failure is None
            return RecorderStatus(
                state=RecorderState.PAUSED if session.timeline.paused else RecorderState.RECORDING,
                run_id=session.run_id,
                elapsed_s=session.timeline.active_seconds(at=self._end(session)),
                devices=frozenset(t.device.id for t in open_tracks),
                lost=frozenset(t.device.id for t in open_tracks if capturing and t.lost(now)),
                error=session.failure,
            )

    def start(self, devices: Sequence[AudioDevice]) -> str:
        if not devices:
            msg = "Select at least one device to record."
            raise ValueError(msg)
        with self._lock:
            if self._session is not None:
                msg = "A recording is already running."
                raise InvalidTransitionError(msg)
            created = self._wall_clock()
            run_id, path = self._store.create_run_dir(created)
            session = _Session(run_id, path, created, Timeline(started_at=self._clock.now()))
            self._session = session
            try:
                for device in devices:
                    self._open_track(session, device)
                self._save(session, RecordingState.RECORDING)
            except BaseException:
                self._abort(session)
                raise
        if self._run_loop:
            self._stop_loop.clear()
            self._loop = threading.Thread(target=self._pump_forever, name="recorder", daemon=True)
            self._loop.start()
        return run_id

    def pause(self) -> None:
        with self._lock:
            session = self._require_session()
            self.pump()
            session.timeline.pause(at=self._clock.now())

    def resume(self) -> None:
        with self._lock:
            self._require_session().timeline.resume(at=self._clock.now())

    def add_device(self, device: AudioDevice) -> None:
        with self._lock:
            session = self._require_session()
            if session.failure is not None:
                raise InvalidTransitionError(session.failure)
            if any(t.open and t.device.id == device.id for t in session.tracks):
                return
            self.pump()
            track = self._open_track(session, device)
            self._pad_to(session, track, at=self._clock.now(), tolerance=0)
            self._save(session, RecordingState.RECORDING)

    def remove_device(self, device_id: str) -> None:
        with self._lock:
            session = self._require_session()
            for track in session.tracks:
                if track.open and track.device.id == device_id:
                    self._close_track(session, track, at=self._clock.now())

    def stop(self) -> RunInfo:
        try:
            return self._stop()
        finally:
            self._stop_loop.set()
            if self._loop is not None and self._loop is not threading.current_thread():
                self._loop.join(timeout=5)

    def _stop(self) -> RunInfo:
        with self._lock:
            session = self._require_session()
            for track in session.tracks:
                if track.open:
                    track.stream.close()
            # Every block was captured before this instant, so all tracks end here together.
            end = self._end(session)
            for track in session.tracks:
                if track.open:
                    self._close_track(session, track, at=end)
            self._session = None
            state = (
                RecordingState.COMPLETE if session.failure is None else RecordingState.INTERRUPTED
            )
            return self._save(session, state, at=end)

    def pump(self) -> None:
        with self._lock:
            session = self._session
            if session is None or session.failure is not None:
                return
            now = self._clock.now()
            for track in session.tracks:
                if track.open:
                    self._drain(session, track)
                    if not session.timeline.paused:
                        self._pad_to(session, track, at=now, tolerance=self._tolerance(track))
                    due = now - track.retried_at >= RECONNECT_EVERY_S
                    if due and not _failed(session) and track.lost(now):
                        self._reconnect(track, now)

    def _reconnect(self, track: _Track, now: float) -> None:
        track.retried_at = now
        blocks = track.blocks
        try:
            stream = self._backend.open_stream(track.device, lambda b, t: blocks.put((b, t)))
        except OSError as error:
            logger.info("%s is still unavailable: %s", track.device.name, error)
            return
        # It counts as back once audio arrives (see `lost`), so a dead device does not flap.
        track.stream.close()
        track.stream = stream
        logger.info("Opened %s again", track.device.name)

    def _pump_forever(self) -> None:
        while not self._stop_loop.wait(PUMP_INTERVAL_S):
            try:
                self.pump()
            except Exception as error:
                # A dead pump would leave the UI showing a recording that captures nothing.
                logger.exception("Recorder pump failed")
                with self._lock:
                    if self._session is not None:
                        self._fail(self._session, error)

    def _open_track(self, session: _Session, device: AudioDevice) -> _Track:
        """Open the device first: if that fails, no file and no track are left behind."""
        info = self._track_info(session, device)
        blocks: queue.SimpleQueue[tuple[Block, float]] = queue.SimpleQueue()
        stream = self._backend.open_stream(device, lambda b, t: blocks.put((b, t)))
        try:
            writer = sf.SoundFile(
                session.path / info.file,
                mode="w",
                samplerate=device.sample_rate,
                channels=1,
                format="FLAC",
                subtype="PCM_16",
            )
        except BaseException:
            stream.close()
            raise
        now = self._clock.now()
        track = _Track(device, info, writer, blocks, stream, heard_at=now, retried_at=now)
        session.tracks.append(track)
        return track

    def _track_info(self, session: _Session, device: AudioDevice) -> TrackInfo:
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

    def _drain(self, session: _Session, track: _Track) -> None:
        rate = track.device.sample_rate
        while True:
            try:
                block, captured_at = track.blocks.get_nowait()
            except queue.Empty:
                return
            track.heard_at = max(track.heard_at, captured_at)
            if session.timeline.is_paused_at(at=captured_at):
                continue
            end = expected_frames(
                active_seconds=session.timeline.active_seconds(at=captured_at), sample_rate=rate
            )
            pad = silence_frames_needed(
                expected=end - len(block), written=track.written, tolerance=self._tolerance(track)
            )
            self._write(session, track, np.zeros(pad, dtype=np.float32))
            self._write(session, track, block)

    def _pad_to(self, session: _Session, track: _Track, *, at: float, tolerance: int) -> None:
        end = expected_frames(
            active_seconds=session.timeline.active_seconds(at=at),
            sample_rate=track.device.sample_rate,
        )
        pad = silence_frames_needed(expected=end, written=track.written, tolerance=tolerance)
        self._write(session, track, np.zeros(pad, dtype=np.float32))

    def _close_track(self, session: _Session, track: _Track, *, at: float) -> None:
        track.stream.close()
        self._drain(session, track)
        self._pad_to(session, track, at=at, tolerance=0)
        track.open = False
        try:
            track.writer.close()
        except Exception as error:
            logger.exception("Cannot finish %s", session.path / track.info.file)
            self._fail(session, error)

    def _write(self, session: _Session, track: _Track, frames: Block) -> None:
        if not len(frames) or session.failure is not None:
            return
        try:
            track.writer.write(np.clip(frames, -1.0, 1.0))
        except Exception as error:
            logger.exception("Cannot write %s", session.path / track.info.file)
            self._fail(session, error)
            return
        track.written += len(frames)

    def _fail(self, session: _Session, error: Exception) -> None:
        """Stop capturing for good, but keep the session so Stop saves what was written."""
        if session.failure is not None:
            return
        session.failure = (
            f"Recording stopped: cannot write the audio files ({error}). Free up space on the "
            "save drive or reconnect it, then press Stop to keep what was recorded so far."
        )
        session.failed_at = self._clock.now()
        for track in session.tracks:
            if track.open:
                track.stream.close()

    def _end(self, session: _Session) -> float:
        """Where the recording ends now: the present, or the moment it could no longer write."""
        return self._clock.now() if session.failed_at is None else session.failed_at

    def _abort(self, session: _Session) -> None:
        """Undo a start that failed: close what was opened and remove the run folder.

        Runs while the start's error propagates, so clean-up problems are logged instead of
        replacing that error.
        """
        self._session = None
        for track in session.tracks:
            track.stream.close()
            try:
                track.writer.close()
            except Exception:
                logger.exception("Cannot close %s", session.path / track.info.file)

        def log(_function: object, path: str, error: BaseException) -> None:
            logger.warning("Cannot remove %s: %s", path, error)

        shutil.rmtree(session.path, onexc=log)

    def _save(
        self, session: _Session, state: RecordingState, *, at: float | None = None
    ) -> RunInfo:
        info = RunInfo(
            id=session.run_id,
            created=session.created,
            duration_s=session.timeline.active_seconds(at=self._clock.now() if at is None else at),
            state=state,
            tracks=tuple(t.info for t in session.tracks),
        )
        self._store.save_info(info)
        return info

    @staticmethod
    def _tolerance(track: _Track) -> int:
        return round(GAP_TOLERANCE_S * track.device.sample_rate)

    def _require_session(self) -> _Session:
        if self._session is None:
            msg = "No recording is running."
            raise InvalidTransitionError(msg)
        return self._session


def _failed(session: _Session) -> bool:
    """Read anew: writing a block can fail the session in the middle of a pump."""
    return session.failure is not None


def _unique_kinds(session: _Session) -> list[TrackKind]:
    """Kinds of the distinct devices recorded so far, so a re-added device does not count twice."""
    seen: dict[str, TrackKind] = {}
    for track in session.tracks:
        seen.setdefault(track.device.id, track.info.kind)
    return list(seen.values())


def _slug(name: str) -> str:
    slug = re.sub(r"[^\w]+", "-", name, flags=re.UNICODE).strip("-")
    return slug[:60] or "device"
