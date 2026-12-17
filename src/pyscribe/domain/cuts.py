"""Parts of a recording the user cut away.

Its audio stays whole, and nothing made of it uses them again.
"""

import math
from collections.abc import Sequence
from typing import Annotated

from pydantic import AfterValidator, BaseModel, model_validator

from pyscribe.domain.formats import STORED

SHORTEST_CUT_S = 0.5


class Cut(BaseModel):
    model_config = STORED

    start_s: float
    end_s: float

    @model_validator(mode="after")
    def _a_span(self) -> "Cut":
        finite = math.isfinite(self.start_s) and math.isfinite(self.end_s)
        if not finite or not 0 <= self.start_s < self.end_s:
            msg = "A cut runs from one time to a later one, both numbers of seconds from 0."
            raise ValueError(msg)
        return self


def _joined(cuts: Sequence[Cut]) -> tuple[Cut, ...]:
    joined: list[Cut] = []
    for cut in sorted(cuts, key=lambda c: c.start_s):
        if joined and cut.start_s <= joined[-1].end_s:
            last = joined.pop()
            joined.append(Cut(start_s=last.start_s, end_s=max(last.end_s, cut.end_s)))
        else:
            joined.append(cut)
    return tuple(joined)


Cuts = Annotated[tuple[Cut, ...], AfterValidator(_joined)]
"""In order and apart, also when written by hand."""


def within(cuts: Sequence[Cut], duration_s: float) -> tuple[Cut, ...]:
    return tuple(
        Cut(start_s=cut.start_s, end_s=min(cut.end_s, duration_s))
        for cut in cuts
        if cut.start_s < duration_s
    )


def cut_length(cuts: Sequence[Cut]) -> float:
    return sum(cut.end_s - cut.start_s for cut in cuts)


def cut_at(cuts: Sequence[Cut], seconds: float) -> Cut | None:
    return next((cut for cut in cuts if cut.start_s <= seconds < cut.end_s), None)


def with_cut(
    cuts: Sequence[Cut], start_s: float, end_s: float, *, duration_s: float
) -> tuple[Cut, ...]:
    if not (math.isfinite(start_s) and math.isfinite(end_s)):
        msg = "The cut's times must be numbers."
        raise ValueError(msg)
    start, end = max(0.0, min(start_s, end_s)), min(duration_s, max(start_s, end_s))
    if end - start < SHORTEST_CUT_S:
        msg = "A cut lasts at least half a second, within the recording: mark a longer part."
        raise ValueError(msg)
    return saved_cuts([*cuts, Cut(start_s=start, end_s=end)], duration_s=duration_s)


def saved_cuts(cuts: Sequence[Cut], *, duration_s: float) -> tuple[Cut, ...]:
    joined = within(_joined(cuts), duration_s)
    if cut_length(joined) >= duration_s:
        msg = "Leave some of the recording uncut; to drop all of it, delete the recording."
        raise ValueError(msg)
    return joined


def without_span(cuts: Sequence[Cut], start_s: float, end_s: float) -> tuple[Cut, ...]:
    kept: list[Cut] = []
    for cut in cuts:
        if cut.start_s < start_s:
            kept.append(Cut(start_s=cut.start_s, end_s=min(cut.end_s, start_s)))
        if cut.end_s > end_s:
            kept.append(Cut(start_s=max(cut.start_s, end_s), end_s=cut.end_s))
    return tuple(kept)
