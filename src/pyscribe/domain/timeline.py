"""Recording time: active seconds exclude pauses, so every track lines up on one clock."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import accumulate

from pyscribe.domain.errors import InvalidTransitionError


@dataclass(slots=True)
class Timeline:
    """Maps monotonic clock readings (seconds) to active, unpaused recording seconds."""

    started_at: float
    _pauses: list[tuple[float, float | None]] = field(
        default_factory=list[tuple[float, float | None]]
    )

    @property
    def paused(self) -> bool:
        return bool(self._pauses) and self._pauses[-1][1] is None

    def pause(self, *, at: float) -> None:
        if self.paused:
            msg = "Recording is already paused."
            raise InvalidTransitionError(msg)
        self._check_order(at)
        self._pauses.append((at, None))

    def resume(self, *, at: float) -> None:
        if not self.paused:
            msg = "Recording is not paused."
            raise InvalidTransitionError(msg)
        self._check_order(at)
        start, _ = self._pauses[-1]
        self._pauses[-1] = (start, at)

    def is_paused_at(self, *, at: float) -> bool:
        return any(start <= at and (end is None or at < end) for start, end in self._pauses)

    def active_seconds(self, *, at: float) -> float:
        # Summing the active stretches (never subtracting pauses from the total) keeps the result
        # exactly >= 0: subtraction cancels to tiny negatives when pause and resume coincide.
        active, cursor = 0.0, self.started_at
        for start, end in self._pauses:
            if start >= at:
                break
            active += start - cursor
            if end is None or end >= at:
                return active
            cursor = end
        return active + max(at - cursor, 0.0)

    def _check_order(self, at: float) -> None:
        last = self.started_at
        if self._pauses:
            start, end = self._pauses[-1]
            last = start if end is None else end
        if at < last:
            msg = f"Timeline event at {at} is before the previous event at {last}."
            raise ValueError(msg)


def expected_frames(*, active_seconds: float, sample_rate: int) -> int:
    return round(active_seconds * sample_rate)


@dataclass(frozen=True, slots=True)
class Arrival:
    """A block of audio that reached a track and has not been written yet."""

    end: int
    """Frames of recording time at which the block's last sample was captured, by the clock."""
    length: int
    age_s: float
    """Seconds since the block arrived."""


@dataclass(frozen=True, slots=True)
class Step:
    """What to do before one block is written."""

    silence: int
    """Frames of silence to write first."""
    skip: int
    """Frames to drop from the start of the block."""


def align(
    arrivals: Sequence[Arrival], *, written: int, tolerance: int, settle_s: float, final: bool
) -> list[Step]:
    """Place the arrived blocks on the clock; return a step for each block that is ready.

    A block is stamped when its callback runs, which is later than its capture whenever the
    callback was delayed. A stall followed by a burst therefore stamps all the audio of the stall
    with the same late time, and looking at one block alone cannot tell that from a real gap.
    The blocks behind it can: audio is contiguous, so a block starts no later than the stamp of
    any block after it minus the audio in between. The track is thus behind the clock by the
    smallest such margin (`late`) and ahead of it by the largest (`early`), judged on every block
    that has arrived, ready or not.

    Only a margin beyond the tolerance is acted on: `late` becomes silence, `early` audio that
    is dropped (a device clock that runs fast). A block behind the clock waits to be written
    until it is `settle_s` old, so the rest of a burst has arrived by then; `final` ends the wait.
    This keeps every written block within the tolerance of the clock, including after stalls.
    """
    totals = list(accumulate(a.length for a in arrivals))
    margins = [a.end - total for a, total in zip(arrivals, totals, strict=True)]
    least = list(accumulate(reversed(margins), min))[::-1]
    most = list(accumulate(reversed(margins), max))[::-1]
    steps: list[Step] = []
    for index, arrival in enumerate(arrivals):
        start = totals[index] - arrival.length - written
        late, early = least[index] + start, most[index] + start
        if late > tolerance:
            if arrival.age_s < settle_s and not final:
                break
            step = Step(silence=late, skip=0)
        elif early < -tolerance:
            step = Step(silence=0, skip=min(-early, arrival.length))
        else:
            step = Step(silence=0, skip=0)
        written += step.silence + arrival.length - step.skip
        steps.append(step)
    return steps
