"""Writes what each device delivered into its track's file, where the recording's clock puts it.

Audio and silence enter a track's file in one place, `TrackWriter._write`, which counts them in
`Track.written` (only a file left empty gets one more frame when it is finished). A write that
fails stops the whole recording: see `Session.fail`.
"""

import logging

import numpy as np

from pyscribe.audio.backend import Block, Clock
from pyscribe.audio.session import Session, Track, failed
from pyscribe.domain.timeline import Arrival, align, expected_frames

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
logger = logging.getLogger(__name__)


class TrackWriter:
    """Writes the blocks a track received, silence for its gaps, and finally the end of its file.

    It runs with the recorder's lock held, and reads the clock only to date a failure.
    """

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    def flush(self, session: Session, track: Track, *, now: float, final: bool) -> None:
        """Write the blocks that have arrived and are ready, each where the clock puts it."""
        track.take(session.timeline)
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

    def pad_quiet(self, session: Session, track: Track, *, now: float) -> None:
        """Fill the time a quiet track (a speaker nothing plays on) has had, but not the latest.

        Without this a gap of hours would be written at once, holding the lock for seconds, when
        the next block or Stop arrives. The lag keeps audio that is still on its way (a stalled
        callback delivering a burst) from being cut: `align` drops what lies before the track's end.
        """
        if not track.pending:
            self._pad_to(session, track, at=now - QUIET_PAD_LAG_S)

    def close_track(self, session: Session, track: Track, *, at: float) -> None:
        """Finish the track's file; its stream was closed before, outside the lock."""
        self.flush(session, track, now=at, final=True)
        self._pad_to(session, track, at=at)
        track.open = False
        try:
            if not track.written:  # a FLAC file with no frame at all is not a file
                track.writer.write(np.zeros(1, dtype=np.float32))
            track.writer.close()
        except Exception as error:
            logger.exception("Cannot finish %s", session.path / track.info.file)
            session.fail(_write_failure(error), at=self._clock.now())

    def _pad_to(self, session: Session, track: Track, *, at: float) -> None:
        end = expected_frames(
            active_seconds=session.timeline.active_seconds(at=at),
            sample_rate=track.device.sample_rate,
        )
        self._write_silence(session, track, end - track.written)

    def _write_silence(self, session: Session, track: Track, frames: int) -> None:
        chunk = round(SILENCE_CHUNK_S * track.device.sample_rate)
        while frames > 0 and not failed(session):
            self._write(session, track, np.zeros(min(frames, chunk), dtype=np.float32))
            frames -= chunk

    def _write(self, session: Session, track: Track, frames: Block) -> None:
        if not len(frames) or session.failure is not None:
            return
        clipped = np.clip(frames, -1.0, 1.0)
        try:
            track.writer.write(clipped)
        except Exception as error:
            logger.exception("Cannot write %s", session.path / track.info.file)
            session.fail(_write_failure(error), at=self._clock.now())
            return
        track.written += len(frames)
        track.peaks.add(clipped)


def _write_failure(error: Exception) -> str:
    return (
        f"Recording stopped: cannot write the audio files ({error}). Free up space on the "
        "save drive or reconnect it, then press Stop to keep what was recorded so far."
    )
