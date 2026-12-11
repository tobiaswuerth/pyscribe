from dataclasses import dataclass

ESTIMATE_AFTER_S = 5.0
"""Before a stage has run this long, its pace says little: a model warming up, a first batch."""
ESTIMATE_AFTER_DONE = 0.02


@dataclass(frozen=True, slots=True)
class Pace:
    stage: str
    first_report_at: float
    first_fraction: float

    def remaining_s(self, now: float, fraction: float) -> float | None:
        done, elapsed = fraction - self.first_fraction, now - self.first_report_at
        if elapsed < ESTIMATE_AFTER_S or done < ESTIMATE_AFTER_DONE:
            return None
        return elapsed * (1.0 - fraction) / done


def pace_after(previous: Pace | None, stage: str, now: float, fraction: float) -> Pace:
    if previous is None or previous.stage != stage or fraction < previous.first_fraction:
        return Pace(stage, now, fraction)
    return previous
