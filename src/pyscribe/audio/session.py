"""The state of one recording: its tracks, where each stands, and whether it can still capture.

The recorder's lock guards all of it; audio callbacks touch nothing but a track's `Inbox`.
"""

import queue
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from pyscribe.audio.backend import Block, InputStream
from pyscribe.audio.peaks import Peaks
from pyscribe.domain.devices import AudioDevice, DeviceKind
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import TrackInfo
from pyscribe.domain.timeline import Timeline, expected_frames

LOST_AFTER_S = 2.0
"""A microphone delivers audio continuously, even in silence; no block for this long means it is
gone (unplugged, disabled). Loopback devices legitimately deliver nothing while nothing plays."""
SUSPEND_GAP_S = 30.0
"""A pump that did not run for this long, with no audio from any device meanwhile, means the
computer slept; the recording pauses at the last pump (see `Session.pause_if_asleep`)."""
SUSPEND_QUIET_S = 1.0
"""Audio captured this close to the wake-up does not count as audio from the sleep."""
SOUND_LEVEL = 1e-4
"""Peak amplitude (-80 dBFS) above which a block counts as sound, not silence or rounding."""


class _Writer(Protocol):
    """What a track's audio goes into: its FLAC file."""

    def write(self, data: Block) -> None: ...

    def close(self) -> None: ...


class Inbox:
    """Where the callbacks of a track's streams leave their blocks for the pump."""

    def __init__(self) -> None:
        self.blocks: queue.SimpleQueue[tuple[Block, float]] = queue.SimpleQueue()
        self.heard_at = 0.0
        """Monotonic time of the last block delivered (or of opening, before the first one)."""

    def put(self, block: Block, captured_at: float) -> None:
        self.heard_at = max(self.heard_at, captured_at)
        self.blocks.put((block, captured_at))


@dataclass(frozen=True, slots=True)
class Pending:
    """A block taken from the inbox that waits for its place in the track's file."""

    block: Block
    stamp: float
    end: int
    """Frames of recording time at which the block ends, by its stamp."""


@dataclass(slots=True)
class Track:
    """One device's track: the stream that feeds it, its file and how far that file is written."""

    device: AudioDevice
    info: TrackInfo
    writer: _Writer
    inbox: Inbox
    stream: InputStream
    retried_at: float
    """Monotonic time of the last attempt to open the device (or of opening it)."""
    pending: list[Pending] = field(default_factory=list[Pending])
    written: int = 0
    open: bool = True
    problem: str | None = None
    """Why the device cannot be opened again, when it is not just gone."""
    last_sound: float = 0.0
    """Monotonic time of the last block with anything but silence in it (or of opening)."""
    closing: bool = False
    """Set once the track is being closed (its stream outside the lock), so it is not reopened."""
    peaks: Peaks = field(init=False)
    """The loudness of what was written, for the lanes shown while recording."""

    def __post_init__(self) -> None:
        self.peaks = Peaks(self.device.sample_rate)

    def lost(self, now: float) -> bool:
        if not self.stream.active:
            return True
        silent_too_long = now - self.inbox.heard_at > LOST_AFTER_S
        return self.device.kind is DeviceKind.INPUT and silent_too_long

    def take(self, timeline: Timeline) -> None:
        """Move the blocks the callbacks left into the track, but not those captured in a pause."""
        rate = self.device.sample_rate
        while True:
            try:
                block, stamp = self.inbox.blocks.get_nowait()
            except queue.Empty:
                return
            if timeline.is_paused_at(at=stamp):
                continue
            if np.abs(block).max(initial=0.0) > SOUND_LEVEL:
                self.last_sound = max(self.last_sound, stamp)
            seconds = timeline.active_seconds(at=stamp)
            end = expected_frames(active_seconds=seconds, sample_rate=rate)
            self.pending.append(Pending(block, stamp, end))


@dataclass(slots=True)
class Session:
    """One recording, from its start until Stop has saved it."""

    run_id: str
    path: Path
    created: datetime
    timeline: Timeline
    tracks: list[Track] = field(default_factory=list[Track])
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

    def fail(self, message: str, *, at: float) -> None:
        """Stop capturing for good, but keep the session so Stop saves what was written.

        The streams are closed by `TrackStreams.close_failed`, once the lock is free.
        """
        if self.failure is not None:
            return
        self.failure = message
        self.failed_at = at

    def ends_at(self, *, now: float) -> float:
        """Where the recording ends: Stop's moment, the moment it could no longer write, or now."""
        if self.ended_at is not None:
            return self.ended_at
        return now if self.failed_at is None else self.failed_at

    def is_recording(self, device: AudioDevice) -> bool:
        return any(t.open and t.device.id == device.id for t in self.tracks)

    def pause_if_asleep(self, now: float) -> None:
        """Pause at the last pump if the computer seems to have slept.

        That is: the pump did not run for SUSPEND_GAP_S and no device delivered anything meanwhile.
        The clock keeps counting through sleep on Windows, so otherwise every track would be
        padded with the whole sleep (hours of silence to write and later transcribe).
        """
        if self.timeline.paused or now - self.last_tick <= SUSPEND_GAP_S:
            return
        open_tracks = [t for t in self.tracks if t.open]
        for track in open_tracks:
            track.take(self.timeline)
        woke_at = now - SUSPEND_QUIET_S
        if any(self.last_tick < p.stamp < woke_at for t in open_tracks for p in t.pending):
            return
        self.timeline.pause(at=self.last_tick)
        self.notice = (
            f"The computer was asleep for {(now - self.last_tick) / 60:.0f} minutes, so the "
            "recording was paused when it fell asleep. Press Resume to continue."
        )
        for track in open_tracks:
            track.pending[:] = [p for p in track.pending if p.stamp <= self.last_tick]


def failed(session: Session) -> bool:
    """Read anew: writing a block can fail the session in the middle of a pump."""
    return session.failure is not None


def require_capturing(current: Session | None, session: Session) -> Session:
    """Refuse a change to a recording that is no longer `current`, is stopping or has failed."""
    if current is not session or session.stopping:
        msg = "No recording is running."
        raise InvalidTransitionError(msg)
    if session.failure is not None:
        raise InvalidTransitionError(session.failure)
    return session


def begin_closing(tracks: Sequence[Track]) -> list[InputStream]:
    """Mark the open tracks as closing, so no reconnect adds a stream; return their streams.

    Closing a stream can take seconds, so the caller does it without holding the lock. A track
    that is already closing is left to whoever began that.
    """
    open_tracks = [t for t in tracks if t.open and not t.closing]
    for track in open_tracks:
        track.closing = True
    return [t.stream for t in open_tracks]


def close_all(streams: Sequence[InputStream]) -> None:
    for stream in streams:
        stream.close()
