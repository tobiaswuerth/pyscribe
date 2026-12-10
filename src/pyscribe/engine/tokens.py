import math
from collections.abc import Sequence

from pyscribe.domain.transcript import Word


def words_from_tokens(
    tokens: Sequence[str], starts: Sequence[float], segment_start: float, segment_end: float
) -> list[Word]:
    low, high = sorted((segment_start, segment_end))
    groups: list[tuple[float, str]] = []
    for token, start in zip(tokens, starts, strict=True):
        if not groups or token.startswith(" "):
            # A model's times can stray: each word starts within its segment, and not before the
            # one before.
            earliest = groups[-1][0] if groups else low
            groups.append((clamped(segment_start + start, earliest, high), token))
        else:
            begin, text = groups[-1]
            groups[-1] = (begin, text + token)
    words = []
    for i, (begin, text) in enumerate(groups):
        end = groups[i + 1][0] if i + 1 < len(groups) else segment_end
        if text.strip():
            words.append(Word(start=begin, end=max(end, begin), text=text.strip()))
    return words


def clamped(time: float, earliest: float, latest: float) -> float:
    """Return the time within [earliest, latest], or earliest for no number (NaN or infinite)."""
    return min(max(time, earliest), latest) if math.isfinite(time) else earliest
