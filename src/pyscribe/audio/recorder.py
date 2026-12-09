"""Records any set of devices into one FLAC track each, all aligned on one clock.

Audio callbacks only enqueue blocks. `pump` (run every 50 ms by a background thread, or directly
by tests) writes them where the clock says they belong, because loopback devices deliver nothing
while nothing plays and a callback can be delayed.

Alignment bound: the audio a track has received is within ALIGN_TOLERANCE_S (40 ms) of the clock.
A device that starts late or goes quiet gets silence for the gap (written GAP_SETTLE_S after the
gap began, when no burst can follow); a stalled callback that delivers its audio in a burst adds
neither silence nor time; a device clock that runs fast or slow is corrected by dropping or
inserting frames as soon as it is ALIGN_TOLERANCE_S off (see `pyscribe.domain.timeline.align`).
Stop fills each track up to the clock, so every track ends within ALIGN_TOLERANCE_S of the
recording's duration: exactly, unless the clock of its device runs fast.

Opening or closing a device can take seconds, so streams are opened and closed outside the lock
that `status` takes. A track that receives nothing is padded up to QUIET_PAD_LAG_S behind the
clock on every pump, so no write is long.

The `Recorder` holds the lock and the running `Session` (`pyscribe.audio.session`); it has the
audio written by a `TrackWriter` (`pyscribe.audio.track_writer`, home of the constants above),
the run's folder kept by `RunFiles` and the devices opened and closed by `TrackStreams`.
"""

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from pyscribe.audio.backend import RECONNECT_EVERY_S, AudioBackend, Clock, MonotonicClock
from pyscribe.audio.lanes import Lanes
from pyscribe.audio.run_files import RunFiles
from pyscribe.audio.session import (
    Inbox,
    Session,
    Track,
    begin_closing,
    close_all,
    failed,
    require_capturing,
)
from pyscribe.audio.track_streams import TrackStreams
from pyscribe.audio.track_writer import TrackWriter
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.storage.runs import RunStore

SILENT_AFTER_S = 60.0
"""A speaker with nothing playing for this long is reported (see `RecorderStatus.silent`)."""
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecorderStatus:
    state: RecorderState
    run_id: str | None = None
    elapsed_s: float = 0.0
    devices: frozenset[str] = frozenset()
    lost: frozenset[str] = frozenset()
    lost_reasons: dict[str, str] = field(default_factory=dict[str, str], hash=False)
    """Why a lost device is not recorded again, where it is more than "unplugged"."""
    error: str | None = None
    """Why the recording stopped capturing; it still has to be stopped to keep what was written."""
    notice: str | None = None
    """Something the user should know about a recording that goes on: it paused by itself."""
    silent: frozenset[str] = frozenset()
    """Speakers that have played nothing for SILENT_AFTER_S. On a call this can mean the call uses
    another output of the same headset (a Bluetooth headset has a hands-free one)."""


@dataclass(frozen=True, slots=True)
class PumpTiming:
    """How often the background thread pumps the devices, and how long Stop waits for it."""

    every_s: float = 0.05
    join_s: float = 5.0
    """The pump thread may be busy opening a device; Stop goes on without it after this."""


class _PumpLoop:
    """Pumps one recording every `timing.every_s` seconds on a thread of its own, until stopped.

    Each recording has its own loop, so a pump still busy reopening a device when the next
    recording starts ends on its own.
    """

    def __init__(
        self, pump: Callable[[], None], fail: Callable[[str], None], timing: PumpTiming
    ) -> None:
        """`fail` stops the recording when a pump raises, which would otherwise go unnoticed."""
        self._pump = pump
        self._fail = fail
        self._timing = timing
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """End the loop; wait up to `timing.join_s` for it, unless this is the loop's own thread."""
        self._stopping.set()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=self._timing.join_s)

    def _run(self) -> None:
        while not self._stopping.wait(self._timing.every_s):
            try:
                self._pump()
            except Exception as error:
                # A dead pump would leave the UI showing a recording that captures nothing.
                logger.exception("Recorder pump failed")
                self._fail(
                    f"Recording stopped unexpectedly: {error}. Press Stop to keep what "
                    "was recorded so far."
                )


class Recorder:
    """Starts, pauses and stops recordings, and pumps their audio into the track files."""

    def __init__(
        self,
        backend: AudioBackend,
        store: RunStore,
        *,
        clock: Clock | None = None,
        wall_clock: Callable[[], datetime],
        pump: PumpTiming | None = PumpTiming(),
    ) -> None:
        """Without `pump` no background thread pumps the devices: the owner calls `pump()`."""
        self._backend = backend
        self._clock = clock or MonotonicClock()
        self._wall_clock = wall_clock
        self._pump_timing = pump
        self._session: Session | None = None
        self._starting = False
        self._lock = threading.RLock()
        self._loop: _PumpLoop | None = None
        self._files = RunFiles(store, self._clock)
        self._writer = TrackWriter(self._clock)
        self._streams = TrackStreams(
            backend, self._files, self._lock, self._clock, lambda: self._session
        )
        self.lanes = Lanes(self._lock, lambda: self._session)

    def status(self) -> RecorderStatus:
        with self._lock:
            session = self._session
            if session is None:
                return RecorderStatus(state=RecorderState.IDLE)
            open_tracks = [t for t in session.tracks if t.open]
            now = self._clock.now()
            capturing = session.failure is None
            lost = [t for t in open_tracks if capturing and t.lost(now)]
            return RecorderStatus(
                state=RecorderState.PAUSED if session.timeline.paused else RecorderState.RECORDING,
                run_id=session.run_id,
                elapsed_s=session.timeline.active_seconds(at=session.ends_at(now=now)),
                devices=frozenset(t.device.id for t in open_tracks),
                lost=frozenset(t.device.id for t in lost),
                lost_reasons={t.device.id: t.problem for t in lost if t.problem is not None},
                error=session.failure,
                notice=session.notice,
                silent=frozenset(t.device.id for t in open_tracks if _silent(session, t, now=now)),
            )

    def start(self, devices: Sequence[AudioDevice]) -> str:
        if not devices:
            msg = "Select at least one device to record."
            raise ValueError(msg)
        with self._lock:
            if self._session is not None or self._starting:
                msg = "A recording is already running."
                raise InvalidTransitionError(msg)
            self._starting = True
        try:
            session = self._open_session(devices)
            with self._lock:
                self._session = session
        finally:
            with self._lock:
                self._starting = False
        if self._pump_timing is not None:
            self._loop = _PumpLoop(self.pump, self._streams.fail, self._pump_timing)
            self._loop.start()
        return session.run_id

    def _open_session(self, devices: Sequence[AudioDevice]) -> Session:
        """Open the devices and create the run, none of it visible to `status` until it is done.

        A device that cannot be opened gets a lost track that is opened again every
        RECONNECT_EVERY_S, so one unplugged headset does not cost the start of a meeting; only
        when no device opens is the start refused.
        """
        session = self._files.create(self._wall_clock())
        try:
            for device in devices:
                self._streams.open_track(session, device)
            _require_an_open_device(session)
            session.last_tick = self._clock.now()
            self._files.save(session, RecordingState.RECORDING)
        except BaseException:
            self._files.abort(session)
            raise
        return session

    def pause(self) -> None:
        with self._lock:
            _require(self._session).timeline.pause(at=self._clock.now())

    def resume(self) -> None:
        with self._lock:
            session = _require(self._session)
            now = self._clock.now()
            session.timeline.resume(at=now)
            session.last_tick, session.notice = now, None

    def add_device(self, device: AudioDevice) -> None:
        with self._lock:
            session = require_capturing(self._session, _require(self._session))
            if session.is_recording(device):
                return
        inbox = Inbox()
        stream = self._backend.open_stream(device, inbox.put)
        with self._lock:
            try:
                admitted = self._streams.admit(session, device, stream, inbox)
            except BaseException:
                stream.close()
                raise
            if admitted:
                self._files.save(session, RecordingState.RECORDING)
            else:
                stream.close()

    def remove_device(self, device_id: str) -> None:
        with self._lock:
            session = _require(self._session)
            tracks = [t for t in session.tracks if t.open and t.device.id == device_id]
            streams = begin_closing(tracks)
        close_all(streams)
        with self._lock:
            for track in tracks:
                if track.open:
                    self._writer.close_track(session, track, at=self._clock.now())

    def stop(self) -> RunInfo:
        with self._lock:
            session = _require(self._session)
            session.stopping = True
            streams = begin_closing(session.tracks)
        close_all(streams)
        with self._lock:
            if self._session is not session:
                msg = "No recording is running."
                raise InvalidTransitionError(msg)
            # Every block was captured before this instant, so all tracks end here together.
            session.ended_at = session.ends_at(now=self._clock.now())
            for track in session.tracks:
                if track.open:
                    self._writer.close_track(session, track, at=session.ended_at)
            state = (
                RecordingState.COMPLETE if session.failure is None else RecordingState.INTERRUPTED
            )
            try:
                info = self._files.save(session, state, at=session.ended_at)
            except OSError as error:
                msg = (
                    f"Cannot save recording.json ({error}). The audio files are complete: free up "
                    "space on the save drive or reconnect it, then press Stop again."
                )
                raise OSError(msg) from error
            self._session = None
        if self._loop is not None:
            self._loop.stop()
        return info

    def pump(self) -> None:
        with self._lock:
            session = self._session
            if session is None:
                return
            now = self._clock.now()
            session.pause_if_asleep(now)
            session.last_tick = now
            reopen: list[Track] = []
            for track in session.tracks:
                if track.open:
                    self._writer.flush(session, track, now=now, final=False)
                    self._writer.pad_quiet(session, track, now=now)
                    due = now - track.retried_at >= RECONNECT_EVERY_S
                    if due and not failed(session) and not track.closing and track.lost(now):
                        track.retried_at = now
                        reopen.append(track)
        for track in reopen:
            self._streams.reconnect(session, track)
        self._streams.close_failed()


def _require(session: Session | None) -> Session:
    if session is None:
        msg = "No recording is running."
        raise InvalidTransitionError(msg)
    return session


def _require_an_open_device(session: Session) -> None:
    """Refuse a start in which not one device could be opened, with the first reason."""
    if all(t.problem for t in session.tracks):
        raise OSError(session.tracks[0].problem)


def _silent(session: Session, track: Track, *, now: float) -> bool:
    timeline = session.timeline
    if track.device.kind is not DeviceKind.OUTPUT or timeline.paused:
        return False
    quiet_s = timeline.active_seconds(at=now) - timeline.active_seconds(at=track.last_sound)
    return quiet_s >= SILENT_AFTER_S
