"""Recording time: active seconds exclude pauses, so every track lines up on one clock."""

from dataclasses import dataclass, field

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


def silence_frames_needed(*, expected: int, written: int, tolerance: int) -> int:
    """Frames of silence that bring a track back to the clock after a gap longer than tolerance.

    Loopback devices deliver no data at all while nothing plays, so without this a track would
    shrink and drift out of sync with the others.
    """
    deficit = expected - written
    return deficit if deficit > tolerance else 0
