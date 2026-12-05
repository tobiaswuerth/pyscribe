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
    listed_now,
)
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind, track_labels
from pyscribe.domain.timeline import Arrival, Timeline, align, expected_frames
from pyscribe.storage.runs import RunStore

ALIGN_TOLERANCE_S = 0.04
"""How far a track may be from the clock before it is corrected. It must exceed the jitter of
audio callbacks; it is the alignment bound of the recording."""
GAP_SETTLE_S = 0.25
"""A block that arrives behind the clock waits this long before the gap is filled with silence,
so that the rest of a burst after a stall has arrived and shows there was no gap."""
QUIET_PAD_LAG_S = 5.0
"""A track that receives nothing is filled with silence up to this long before the clock, so no
single write is long. A callback that stalls for longer than this and then delivers a burst loses
the start of the burst, which the silence already stands for."""
SILENCE_CHUNK_S = 10.0
"""Silence is written in pieces of this length, so a gap of hours does not fill the memory."""
LOST_AFTER_S = 2.0
"""A microphone delivers audio continuously, even in silence; no block for this long means it is
gone (unplugged, disabled). Loopback devices legitimately deliver nothing while nothing plays."""
SILENT_AFTER_S = 60.0
"""A speaker with nothing playing for this long is reported (see `RecorderStatus.silent`)."""
SUSPEND_GAP_S = 30.0
"""A pump that did not run for this long, with no audio from any device meanwhile, means the
computer slept; the recording pauses at the last pump (see `Recorder._pause_if_asleep`)."""
SUSPEND_QUIET_S = 1.0
"""Audio captured this close to the wake-up does not count as audio from the sleep."""
SOUND_LEVEL = 1e-4
"""Peak amplitude (-80 dBFS) above which a block counts as sound, not silence or rounding."""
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
    lost_reasons: dict[str, str] = field(default_factory=dict[str, str], hash=False)
    """Why a lost device is not recorded again, where it is more than "unplugged"."""
    error: str | None = None
    """Why the recording stopped capturing; it still has to be stopped to keep what was written."""
    notice: str | None = None
    """Something the user should know about a recording that goes on: it paused by itself."""
    silent: frozenset[str] = frozenset()
    """Speakers that have played nothing for SILENT_AFTER_S. On a call this can mean the call uses
    another output of the same headset (a Bluetooth headset has a hands-free one)."""


class _Writer(Protocol):
    def write(self, data: Block) -> None: ...

    def close(self) -> None: ...


class _Inbox:
    """Where the callbacks of a track's streams leave their blocks for the pump."""

    def __init__(self) -> None:
        self.blocks: queue.SimpleQueue[tuple[Block, float]] = queue.SimpleQueue()
        self.heard_at = 0.0
        """Monotonic time of the last block delivered (or of opening, before the first one)."""

    def put(self, block: Block, captured_at: float) -> None:
        self.heard_at = max(self.heard_at, captured_at)
        self.blocks.put((block, captured_at))


@dataclass(frozen=True, slots=True)
class _Pending:
    block: Block
    stamp: float
    end: int
    """Frames of recording time at which the block ends, by its stamp."""


@dataclass(slots=True)
class _Track:
    device: AudioDevice
    info: TrackInfo
    writer: _Writer
    inbox: _Inbox
    stream: InputStream
    retried_at: float
    """Monotonic time of the last attempt to open the device (or of opening it)."""
    pending: list[_Pending] = field(default_factory=list[_Pending])
    written: int = 0
    open: bool = True
    problem: str | None = None
    """Why the device cannot be opened again, when it is not just gone."""
    last_sound: float = 0.0
    """Monotonic time of the last block with anything but silence in it (or of opening)."""
    closing: bool = False
    """Set once the track is being closed (its stream outside the lock), so it is not reopened."""

    def lost(self, now: float) -> bool:
        if not self.stream.active:
            return True
        silent_too_long = now - self.inbox.heard_at > LOST_AFTER_S
        return self.device.kind is DeviceKind.INPUT and silent_too_long


@dataclass(slots=True)
class _Session:
    run_id: str
    path: Path
    created: datetime
    timeline: Timeline
    tracks: list[_Track] = field(default_factory=list[_Track])
    last_tick: float = 0.0
    """Monotonic time of the last pump, of a resume, or of the end of the start."""
    notice: str | None = None
    """Why the recording paused by itself."""
    stopping: bool = False
    """Set when Stop begins closing the streams, so no device is added after that."""
    failure: str | None = None
    failed_at: float | None = None
    ended_at: float | None = None
    """Set once Stop has closed the tracks, so that repeating a Stop that could not save ends at
    the same moment."""


@dataclass(frozen=True, slots=True)
class PumpTiming:
    """How often the background thread pumps the devices, and how long Stop waits for it."""

    every_s: float = 0.05
    join_s: float = 5.0
    """The pump thread may be busy opening a device; Stop goes on without it after this."""


class Recorder:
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
        self._store = store
        self._clock = clock or MonotonicClock()
        self._wall_clock = wall_clock
        self._pump_timing = pump
        self._session: _Session | None = None
        self._starting = False
        self._lock = threading.RLock()
        self._loop: tuple[threading.Thread, threading.Event] | None = None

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
                elapsed_s=session.timeline.active_seconds(at=self._end(session)),
                devices=frozenset(t.device.id for t in open_tracks),
                lost=frozenset(t.device.id for t in lost),
                lost_reasons={t.device.id: t.problem for t in lost if t.problem is not None},
                error=session.failure,
                notice=session.notice,
                silent=frozenset(
                    t.device.id for t in open_tracks if self._silent(session, t, now=now)
                ),
            )

    @staticmethod
    def _silent(session: _Session, track: _Track, *, now: float) -> bool:
        timeline = session.timeline
        if track.device.kind is not DeviceKind.OUTPUT or timeline.paused:
            return False
        quiet_s = timeline.active_seconds(at=now) - timeline.active_seconds(at=track.last_sound)
        return quiet_s >= SILENT_AFTER_S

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
            stopping = threading.Event()
            thread = threading.Thread(
                target=self._pump_forever,
                args=(stopping, self._pump_timing.every_s),
                name="recorder",
                daemon=True,
            )
            self._loop = (thread, stopping)
            thread.start()
        return session.run_id

    def _open_session(self, devices: Sequence[AudioDevice]) -> _Session:
        """Open the devices and create the run, none of it visible to `status` until it is done.

        A device that cannot be opened gets a lost track that is opened again every
        RECONNECT_EVERY_S, so one unplugged headset does not cost the start of a meeting; only
        when no device opens is the start refused.
        """
        created = self._wall_clock()
        run_id, path = self._store.create_run_dir(created)
        session = _Session(run_id, path, created, Timeline(started_at=self._clock.now()))
        try:
            for device in devices:
                self._open_track(session, device)
            _require_an_open_device(session)
            session.last_tick = self._clock.now()
            self._save(session, RecordingState.RECORDING)
        except BaseException:
            self._abort(session)
            raise
        return session

    def pause(self) -> None:
        with self._lock:
            self._require_session().timeline.pause(at=self._clock.now())

    def resume(self) -> None:
        with self._lock:
            session = self._require_session()
            now = self._clock.now()
            session.timeline.resume(at=now)
            session.last_tick, session.notice = now, None

    def add_device(self, device: AudioDevice) -> None:
        with self._lock:
            session = self._require_capturing(self._require_session())
            if self._recording(session, device):
                return
        inbox = _Inbox()
        stream = self._backend.open_stream(device, inbox.put)
        with self._lock:
            try:
                admitted = self._admit(session, device, stream, inbox)
            except BaseException:
                stream.close()
                raise
            if admitted:
                self._save(session, RecordingState.RECORDING)
            else:
                stream.close()

    def _admit(
        self, session: _Session, device: AudioDevice, stream: InputStream, inbox: _Inbox
    ) -> bool:
        """Add a device opened while the lock was free, unless the recording moved on meanwhile."""
        self._require_capturing(session)
        if self._recording(session, device):
            return False
        self._register(session, device, stream, inbox)
        return True

    def remove_device(self, device_id: str) -> None:
        with self._lock:
            session = self._require_session()
            tracks = [t for t in session.tracks if t.open and t.device.id == device_id]
            streams = _begin_closing(tracks)
        _close_all(streams)
        with self._lock:
            for track in tracks:
                if track.open:
                    self._close_track(session, track, at=self._clock.now())

    def stop(self) -> RunInfo:
        info = self._stop()
        if self._loop is not None and self._pump_timing is not None:
            thread, stopping = self._loop
            stopping.set()
            if thread is not threading.current_thread():
                thread.join(timeout=self._pump_timing.join_s)
        return info

    def _stop(self) -> RunInfo:
        with self._lock:
            session = self._require_session()
            session.stopping = True
            streams = _begin_closing(session.tracks)
        _close_all(streams)
        with self._lock:
            if self._session is not session:
                msg = "No recording is running."
                raise InvalidTransitionError(msg)
            # Every block was captured before this instant, so all tracks end here together.
            session.ended_at = self._end(session)
            for track in session.tracks:
                if track.open:
                    self._close_track(session, track, at=session.ended_at)
            state = (
                RecordingState.COMPLETE if session.failure is None else RecordingState.INTERRUPTED
            )
            try:
                info = self._save(session, state, at=session.ended_at)
            except OSError as error:
                msg = (
                    f"Cannot save recording.json ({error}). The audio files are complete: free up "
                    "space on the save drive or reconnect it, then press Stop again."
                )
                raise OSError(msg) from error
            self._session = None
            return info

    def pump(self) -> None:
        with self._lock:
            session = self._session
            if session is None:
                return
            now = self._clock.now()
            self._pause_if_asleep(session, now)
            session.last_tick = now
            reopen: list[_Track] = []
            for track in session.tracks:
                if track.open:
                    self._flush(session, track, now=now, final=False)
                    self._pad_quiet(session, track, now=now)
                    due = now - track.retried_at >= RECONNECT_EVERY_S
                    if due and not _failed(session) and not track.closing and track.lost(now):
                        track.retried_at = now
                        reopen.append(track)
        for track in reopen:
            self._reconnect(session, track)
        self._close_failed_streams()

    def _pause_if_asleep(self, session: _Session, now: float) -> None:
        """Pause at the last pump if the computer seems to have slept.

        That is: the pump did not run for SUSPEND_GAP_S and no device delivered anything meanwhile.
        The clock keeps counting through sleep on Windows, so otherwise every track would be
        padded with the whole sleep (hours of silence to write and later transcribe).
        """
        if session.timeline.paused or now - session.last_tick <= SUSPEND_GAP_S:
            return
        open_tracks = [t for t in session.tracks if t.open]
        for track in open_tracks:
            self._take(session, track)
        woke_at = now - SUSPEND_QUIET_S
        if any(session.last_tick < p.stamp < woke_at for t in open_tracks for p in t.pending):
            return
        session.timeline.pause(at=session.last_tick)
        session.notice = (
            f"The computer was asleep for {(now - session.last_tick) / 60:.0f} minutes, so the "
            "recording was paused when it fell asleep. Press Resume to continue."
        )
        for track in open_tracks:
            track.pending[:] = [p for p in track.pending if p.stamp <= session.last_tick]

    def _close_failed_streams(self) -> None:
        """Close, outside the lock, the streams of a recording that can no longer capture."""
        with self._lock:
            session = self._session
            if session is None or session.failure is None:
                return
            streams = _begin_closing(session.tracks)
        _close_all(streams)

    def _reconnect(self, session: _Session, track: _Track) -> None:
        """Open a lost device again as the backend lists it now, without holding the lock."""
        listed = listed_now(self._backend, track.device)
        device = listed or track.device
        if device.sample_rate != track.device.sample_rate:
            self._report_rate_change(track, device)
            return
        try:
            stream = self._backend.open_stream(device, track.inbox.put)
        except OSError as error:
            if listed is not None:  # a device that is not listed is just unplugged
                self._report_problem(
                    track, f"{device.name} is present but cannot be opened: {error}"
                )
            return
        # It counts as back once audio arrives (see `lost`), so a dead device does not flap.
        with self._lock:
            current = (
                self._session is session
                and track.open
                and not track.closing
                and session.failure is None
            )
            stale = track.stream if current else stream
            if current:
                track.stream, track.problem = stream, None
        stale.close()
        if current:
            logger.info("Opened %s again", device.name)

    def _report_rate_change(self, track: _Track, device: AudioDevice) -> None:
        """Keep the device lost, since a track keeps the rate of its file, and say why once."""
        message = (
            f"{device.name} now runs at {device.sample_rate} Hz, not the "
            f"{track.device.sample_rate} Hz of its track. A track keeps one rate, so it stays "
            "silent until the device is set back; start a new recording to capture it at the new "
            "rate."
        )
        self._report_problem(track, message)

    def _report_problem(self, track: _Track, message: str) -> None:
        """Show why a lost device stays lost, and log it once, not at every retry."""
        with self._lock:
            changed = track.problem != message
            track.problem = message
        if changed:
            logger.warning("%s", message)

    def _pump_forever(self, stopping: threading.Event, every_s: float) -> None:
        """Pump every `every_s` seconds until `stopping` is set.

        Each recording has its own event, so a pump still busy reopening a device when the next
        recording starts ends on its own.
        """
        while not stopping.wait(every_s):
            try:
                self.pump()
            except Exception as error:
                # A dead pump would leave the UI showing a recording that captures nothing.
                logger.exception("Recorder pump failed")
                with self._lock:
                    if self._session is not None:
                        self._fail(
                            self._session,
                            f"Recording stopped unexpectedly: {error}. Press Stop to keep what "
                            "was recorded so far.",
                        )
                self._close_failed_streams()

    def _open_track(self, session: _Session, device: AudioDevice) -> _Track:
        """Open the device first, so a failing stream leaves no file behind.

        A device that cannot be opened gets a lost track, which is opened again later.
        """
        inbox = _Inbox()
        try:
            stream = self._backend.open_stream(device, inbox.put)
        except OSError as error:
            logger.warning("Cannot open %s, will try again: %s", device.name, error)
            return self._register(session, device, _UNAVAILABLE, inbox, problem=str(error))
        try:
            return self._register(session, device, stream, inbox)
        except BaseException:
            stream.close()
            raise

    def _register(
        self,
        session: _Session,
        device: AudioDevice,
        stream: InputStream,
        inbox: _Inbox,
        problem: str | None = None,
    ) -> _Track:
        info = self._track_info(session, device)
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
        track = _Track(
            device, info, writer, inbox, stream, retried_at=now, problem=problem, last_sound=now
        )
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

    def _flush(self, session: _Session, track: _Track, *, now: float, final: bool) -> None:
        """Write the blocks that have arrived and are ready, each where the clock puts it."""
        self._take(session, track)
        arrivals = [Arrival(p.end, len(p.block), now - p.stamp) for p in track.pending]
        steps = align(
            arrivals,
            written=track.written,
            tolerance=round(ALIGN_TOLERANCE_S * track.device.sample_rate),
            settle_s=GAP_SETTLE_S,
            final=final,
        )
        for step, pending in zip(steps, track.pending, strict=False):
            self._write_silence(session, track, step.silence)
            self._write(session, track, pending.block[step.skip :])
        del track.pending[: len(steps)]

    def _take(self, session: _Session, track: _Track) -> None:
        """Move the blocks the callbacks left into the track, but not those captured in a pause."""
        rate = track.device.sample_rate
        while True:
            try:
                block, stamp = track.inbox.blocks.get_nowait()
            except queue.Empty:
                return
            if session.timeline.is_paused_at(at=stamp):
                continue
            if np.abs(block).max(initial=0.0) > SOUND_LEVEL:
                track.last_sound = max(track.last_sound, stamp)
            seconds = session.timeline.active_seconds(at=stamp)
            end = expected_frames(active_seconds=seconds, sample_rate=rate)
            track.pending.append(_Pending(block, stamp, end))

    def _pad_quiet(self, session: _Session, track: _Track, *, now: float) -> None:
        """Fill the time a quiet track (a speaker nothing plays on) has had, but not the latest.

        Without this a gap of hours would be written at once, holding the lock for seconds, when
        the next block or Stop arrives. The lag keeps audio that is still on its way (a stalled
        callback delivering a burst) from being cut: `align` drops what lies before the track's end.
        """
        if not track.pending:
            self._pad_to(session, track, at=now - QUIET_PAD_LAG_S)

    def _pad_to(self, session: _Session, track: _Track, *, at: float) -> None:
        end = expected_frames(
            active_seconds=session.timeline.active_seconds(at=at),
            sample_rate=track.device.sample_rate,
        )
        self._write_silence(session, track, end - track.written)

    def _close_track(self, session: _Session, track: _Track, *, at: float) -> None:
        """Finish the track's file; its stream was closed before, outside the lock."""
        self._flush(session, track, now=at, final=True)
        self._pad_to(session, track, at=at)
        track.open = False
        try:
            if not track.written:  # a FLAC file with no frame at all is not a file
                track.writer.write(np.zeros(1, dtype=np.float32))
            track.writer.close()
        except Exception as error:
            logger.exception("Cannot finish %s", session.path / track.info.file)
            self._fail(session, _write_failure(error))

    def _write_silence(self, session: _Session, track: _Track, frames: int) -> None:
        chunk = round(SILENCE_CHUNK_S * track.device.sample_rate)
        while frames > 0 and not _failed(session):
            self._write(session, track, np.zeros(min(frames, chunk), dtype=np.float32))
            frames -= chunk

    def _write(self, session: _Session, track: _Track, frames: Block) -> None:
        if not len(frames) or session.failure is not None:
            return
        try:
            track.writer.write(np.clip(frames, -1.0, 1.0))
        except Exception as error:
            logger.exception("Cannot write %s", session.path / track.info.file)
            self._fail(session, _write_failure(error))
            return
        track.written += len(frames)

    def _fail(self, session: _Session, message: str) -> None:
        """Stop capturing for good, but keep the session so Stop saves what was written.

        The streams are closed by `_close_failed_streams`, once the lock is free.
        """
        if session.failure is not None:
            return
        session.failure = message
        session.failed_at = self._clock.now()

    def _end(self, session: _Session) -> float:
        """Where the recording ends: Stop's moment, the moment it could no longer write, or now."""
        if session.ended_at is not None:
            return session.ended_at
        return self._clock.now() if session.failed_at is None else session.failed_at

    def _abort(self, session: _Session) -> None:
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
    def _recording(session: _Session, device: AudioDevice) -> bool:
        return any(t.open and t.device.id == device.id for t in session.tracks)

    def _require_capturing(self, session: _Session) -> _Session:
        if self._session is not session or session.stopping:
            msg = "No recording is running."
            raise InvalidTransitionError(msg)
        if session.failure is not None:
            raise InvalidTransitionError(session.failure)
        return session

    def _require_session(self) -> _Session:
        if self._session is None:
            msg = "No recording is running."
            raise InvalidTransitionError(msg)
        return self._session


def _require_an_open_device(session: _Session) -> None:
    """Refuse a start in which not one device could be opened, with the first reason."""
    if all(t.problem for t in session.tracks):
        raise OSError(session.tracks[0].problem)


class _UnavailableStream:
    """Stands in for the stream of a device that could not be opened: lost until reopened."""

    active = False

    def close(self) -> None:
        """Nothing to release."""


_UNAVAILABLE = _UnavailableStream()


def _begin_closing(tracks: Sequence[_Track]) -> list[InputStream]:
    """Mark the open tracks as closing, so no reconnect adds a stream; return their streams.

    Closing a stream can take seconds, so the caller does it without holding the lock. A track
    that is already closing is left to whoever began that.
    """
    open_tracks = [t for t in tracks if t.open and not t.closing]
    for track in open_tracks:
        track.closing = True
    return [t.stream for t in open_tracks]


def _close_all(streams: Sequence[InputStream]) -> None:
    for stream in streams:
        stream.close()


def _write_failure(error: Exception) -> str:
    return (
        f"Recording stopped: cannot write the audio files ({error}). Free up space on the "
        "save drive or reconnect it, then press Stop to keep what was recorded so far."
    )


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
