"""Parts of a recording the user cut away.

Its audio stays whole, and nothing made of it uses them again.
"""

import math
from collections.abc import Sequence

from pydantic import BaseModel, model_validator

from pyscribe.domain.formats import STORED
from pyscribe.domain.transcript import Transcript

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
    joined = _joined([*cuts, Cut(start_s=start, end_s=end)])
    if cut_length(joined) >= duration_s:
        msg = "Leave some of the recording uncut; to drop all of it, delete the recording."
        raise ValueError(msg)
    return joined


def without_cut(cuts: Sequence[Cut], seconds: float) -> tuple[Cut, ...]:
    restored = cut_at(cuts, seconds)
    return tuple(cut for cut in cuts if cut is not restored)


def kept_transcript(transcript: Transcript, cuts: Sequence[Cut]) -> Transcript:
    # A line goes when its middle is cut: most of what was said in it then was.
    if not cuts:
        return transcript
    kept = tuple(u for u in transcript.utterances if cut_at(cuts, (u.start + u.end) / 2) is None)
    return transcript.model_copy(update={"utterances": kept})


def _joined(cuts: Sequence[Cut]) -> tuple[Cut, ...]:
    joined: list[Cut] = []
    for cut in sorted(cuts, key=lambda c: c.start_s):
        if joined and cut.start_s <= joined[-1].end_s:
            last = joined.pop()
            joined.append(Cut(start_s=last.start_s, end_s=max(last.end_s, cut.end_s)))
        else:
            joined.append(cut)
    return tuple(joined)
