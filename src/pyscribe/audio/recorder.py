"""Records any set of devices into one FLAC track each, all aligned on one clock.

Audio callbacks only enqueue blocks. `pump` (run every 50 ms by a background thread, or directly
by tests) writes them and pads silence by the clock, because loopback devices deliver nothing while
nothing plays. When a recording stops every track has the same length.
"""

import queue
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from pyscribe.audio.backend import AudioBackend, Block, Clock, InputStream, MonotonicClock
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.domain.timeline import Timeline, expected_frames, silence_frames_needed
from pyscribe.storage.runs import RunStore

PUMP_INTERVAL_S = 0.05
GAP_TOLERANCE_S = 0.2
"""Shortfalls up to this are callback jitter; longer ones are filled with silence."""
_TRACK_KIND = {DeviceKind.INPUT: TrackKind.INPUT, DeviceKind.OUTPUT: TrackKind.OUTPUT}
_FILE_KIND = {DeviceKind.INPUT: "mic", DeviceKind.OUTPUT: "system"}


@dataclass(frozen=True, slots=True)
class RecorderStatus:
    state: RecorderState
    run_id: str | None = None
    elapsed_s: float = 0.0
    devices: frozenset[str] = frozenset()
    lost: frozenset[str] = frozenset()


@dataclass(slots=True)
class _Track:
    device: AudioDevice
    info: TrackInfo
    writer: sf.SoundFile
    blocks: "queue.SimpleQueue[tuple[Block, float]]"
    stream: InputStream | None = None
    written: int = 0
    open: bool = True


@dataclass(slots=True)
class _Session:
    run_id: str
    path: Path
    created: datetime
    timeline: Timeline
    tracks: list[_Track] = field(default_factory=list[_Track])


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
            return RecorderStatus(
                state=RecorderState.PAUSED if session.timeline.paused else RecorderState.RECORDING,
                run_id=session.run_id,
                elapsed_s=session.timeline.active_seconds(at=self._clock.now()),
                devices=frozenset(t.device.id for t in open_tracks),
                lost=frozenset(
                    t.device.id for t in open_tracks if t.stream is not None and not t.stream.active
                ),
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
            except BaseException:
                self._abort(session)
                raise
            self._save(session, RecordingState.RECORDING)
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
        with self._lock:
            session = self._require_session()
            for track in session.tracks:
                if track.open and track.stream is not None:
                    track.stream.close()
            # Every block was captured before this instant, so all tracks end here together.
            end = self._clock.now()
            for track in session.tracks:
                if track.open:
                    self._close_track(session, track, at=end)
            self._session = None
            info = self._save(session, RecordingState.COMPLETE, at=end)
        self._stop_loop.set()
        if self._loop is not None and self._loop is not threading.current_thread():
            self._loop.join(timeout=5)
        return info

    def pump(self) -> None:
        with self._lock:
            if self._session is None:
                return
            now = self._clock.now()
            for track in self._session.tracks:
                if track.open:
                    self._drain(self._session, track)
                    if not self._session.timeline.paused:
                        self._pad_to(self._session, track, at=now, tolerance=self._tolerance(track))

    def _pump_forever(self) -> None:
        while not self._stop_loop.wait(PUMP_INTERVAL_S):
            self.pump()

    def _open_track(self, session: _Session, device: AudioDevice) -> _Track:
        info = self._track_info(session, device)
        writer = sf.SoundFile(
            session.path / info.file,
            mode="w",
            samplerate=device.sample_rate,
            channels=1,
            format="FLAC",
            subtype="PCM_16",
        )
        blocks: queue.SimpleQueue[tuple[Block, float]] = queue.SimpleQueue()
        track = _Track(device, info, writer, blocks)
        session.tracks.append(track)
        track.stream = self._backend.open_stream(device, lambda b, t: blocks.put((b, t)))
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
            if session.timeline.is_paused_at(at=captured_at):
                continue
            end = expected_frames(
                active_seconds=session.timeline.active_seconds(at=captured_at), sample_rate=rate
            )
            pad = silence_frames_needed(
                expected=end - len(block), written=track.written, tolerance=self._tolerance(track)
            )
            self._write(track, np.zeros(pad, dtype=np.float32))
            self._write(track, block)

    def _pad_to(self, session: _Session, track: _Track, *, at: float, tolerance: int) -> None:
        end = expected_frames(
            active_seconds=session.timeline.active_seconds(at=at),
            sample_rate=track.device.sample_rate,
        )
        pad = silence_frames_needed(expected=end, written=track.written, tolerance=tolerance)
        self._write(track, np.zeros(pad, dtype=np.float32))

    def _close_track(self, session: _Session, track: _Track, *, at: float) -> None:
        if track.stream is not None:
            track.stream.close()
        self._drain(session, track)
        self._pad_to(session, track, at=at, tolerance=0)
        track.writer.close()
        track.open = False

    def _abort(self, session: _Session) -> None:
        for track in session.tracks:
            if track.stream is not None:
                track.stream.close()
            track.writer.close()
        self._session = None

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

    @staticmethod
    def _write(track: _Track, frames: Block) -> None:
        if len(frames):
            track.writer.write(np.clip(frames, -1.0, 1.0))
            track.written += len(frames)

    def _require_session(self) -> _Session:
        if self._session is None:
            msg = "No recording is running."
            raise InvalidTransitionError(msg)
        return self._session


def _unique_kinds(session: _Session) -> list[TrackKind]:
    """Kinds of the distinct devices recorded so far, so a re-added device does not count twice."""
    seen: dict[str, TrackKind] = {}
    for track in session.tracks:
        seen.setdefault(track.device.id, track.info.kind)
    return list(seen.values())


def _slug(name: str) -> str:
    slug = re.sub(r"[^\w]+", "-", name, flags=re.UNICODE).strip("-")
    return slug[:60] or "device"
