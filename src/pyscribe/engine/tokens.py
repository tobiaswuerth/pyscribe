"""Turning sub-word tokens with start times into words (Parakeet emits tokens, not words)."""

from collections.abc import Sequence

from pyscribe.domain.transcript import Word


def words_from_tokens(
    tokens: Sequence[str], starts: Sequence[float], segment_start: float, segment_end: float
) -> list[Word]:
    """Join tokens into words: a leading space starts a word, which ends where the next starts."""
    groups: list[tuple[float, str]] = []
    for token, start in zip(tokens, starts, strict=True):
        if not groups or token.startswith(" "):
            groups.append((segment_start + start, token))
        else:
            begin, text = groups[-1]
            groups[-1] = (begin, text + token)
    words = []
    for i, (begin, text) in enumerate(groups):
        end = groups[i + 1][0] if i + 1 < len(groups) else segment_end
        if text.strip():
            words.append(Word(start=begin, end=max(end, begin), text=text.strip()))
    return words
