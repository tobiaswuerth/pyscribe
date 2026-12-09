"""Finding recordings by the words they hold, whatever their case and accents, typos forgiven.

Every word of a query must be found in a recording: inside one of its words (so a word being typed
already finds), or as a whole word misspelled by a few letters. Exact finds rank before misspelled
ones, then the title before the details before the summary before the transcript.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from functools import cache, lru_cache
from itertools import islice

_LAST_CODE_POINT = 0x10FFFF
TYPO_FROM = 5
"""The shortest word in which one typo is forgiven; shorter ones would match too much."""
TWO_TYPOS_FROM = 9
BEFORE = 20
AFTER = 80
"""How many characters of context a snippet shows around the word it was found by."""
ELLIPSIS = "…"
_SPACE = str.maketrans("\n\r\t\f\v", "     ")

Similar = Callable[[str, int], Mapping[str, int]]
"""The words of the recordings within `typos` edits of a query word, each with its edits."""


class Where(IntEnum):
    """Where a word was found, best first."""

    TITLE = 0
    DETAILS = 1
    SUMMARY = 2
    TRANSCRIPT = 3


_SNIPPETS = (Where.SUMMARY, Where.TRANSCRIPT)
"""The fields a hit is shown in; the list shows the title and the details already."""


@cache
def _word() -> re.Pattern[str]:
    """Return what a word is: letters, digits and the marks on them (accents, vowel signs).

    Word characters alone leave the marks out, so a word would be cut at each one, as a Hindi word
    at each vowel sign.
    Built on first use: finding the marks takes a tenth of a second.
    """
    marks: list[list[int]] = []
    for code in range(_LAST_CODE_POINT + 1):
        if unicodedata.category(chr(code)).startswith("M"):
            if marks and marks[-1][1] == code - 1:
                marks[-1][1] = code
            else:
                marks.append([code, code])
    ranges = "".join(f"{re.escape(chr(first))}-{re.escape(chr(last))}" for first, last in marks)
    return re.compile(rf"[\w{ranges}]+")


def fold(text: str) -> str:
    """Return the text as it is searched: without case and accents ('Straße' is 'strasse')."""
    # Decomposing first lowers what decomposes to capitals ('🄐' is '(A)'); upper-casing before
    # folding joins letters that differ in case one way only (the dotless i and i are both 'I').
    plain = _without_marks(unicodedata.normalize("NFKD", text))
    return _without_marks(unicodedata.normalize("NFKD", plain.upper().casefold()))


def _without_marks(text: str) -> str:
    """Case-fold each character and drop the marks.

    A mark that is a letter in capitals (the Greek iota under a vowel) becomes that letter, as
    the capitals spell it.
    """
    return "".join(
        folded
        for char in text
        if len(folded := char.casefold()) > 1 or not unicodedata.combining(folded)
    )


@lru_cache(maxsize=1 << 16)
def _fold_word(word: str) -> str:
    return "".join(fold(word).split())


def terms(query: str) -> list[str]:
    """Return the words of a query as they are searched for, each folded as a recording's word.

    Words are found before they are folded, as in a recording: folding may turn a letter into a
    letter and a sign ('Ŀ' is 'L·'), which must stay one word on both sides.
    """
    words = map(_fold_word, _word().findall(query))
    return [word for word in words if word]


def typos_allowed(term: str) -> int:
    """Return how many letters a word of the query may be off by; none without letters."""
    if not any(char.isalpha() for char in term):  # a number, a time, part of a recording's id
        return 0
    if len(term) >= TWO_TYPOS_FROM:
        return 2
    return 1 if len(term) >= TYPO_FROM else 0


class Text:
    """A text as it is searched: its words folded, each between spaces.

    Where a word is in the original is found again only for the few words a snippet shows.
    """

    __slots__ = ("count", "folded", "original", "vocabulary")

    def __init__(self, original: str) -> None:
        """Take the text with its accents composed: a letter split from its accent is one word."""
        self.original = unicodedata.normalize("NFC", original)
        words = list(map(_fold_word, _word().findall(self.original)))
        self.count = len(words)
        self.vocabulary = frozenset(words)
        self.folded = " " + " ".join(words) + " "
        """A part of a word is found inside this, a whole word with the spaces around it."""

    def find(self, part: str) -> int | None:
        """Return the index of the first word that holds `part`; None if none does."""
        at = self.folded.find(part)
        # Word k follows the (k + 1)th space, whether `part` starts in the word or at its space.
        return None if at < 0 else self.folded.count(" ", 0, at + 1) - 1

    def spans(self, first: int, last: int) -> list[tuple[int, int]]:
        """Return where words `first` to `last` are in the original."""
        words = _word().finditer(self.original)
        return [match.span() for match in islice(words, first, last + 1)]


@dataclass(frozen=True, slots=True)
class Snippet:
    """The words around a hit, on one line, with the words that were found marked."""

    text: str
    marks: tuple[tuple[int, int], ...]
    where: Where


@dataclass(frozen=True, slots=True)
class Hit:
    id: str
    typos: int
    """How many letters the words found differ by from the query's, in all."""
    places: int
    """The sum of where each word was found: lower is better."""
    snippet: Snippet | None


@dataclass(frozen=True, slots=True)
class _Found:
    typos: int
    where: Where
    word: int


class _Query:
    """The words of a query, and the words of the recordings each may be a misspelling of."""

    def __init__(self, query: str, similar: Similar) -> None:
        words = terms(query)
        self.terms = [(term, _part(term, last=n == len(words) - 1)) for n, term in enumerate(words)]
        """Each word, and what it is looked for as in a folded text."""
        self._similar = similar
        self._candidates: dict[str, Mapping[str, int]] = {}

    def candidates(self, term: str) -> Mapping[str, int]:
        if term not in self._candidates:
            typos = typos_allowed(term)
            self._candidates[term] = self._similar(term, typos) if typos else {}
        return self._candidates[term]

    def find(self, term: str, part: str, fields: Mapping[Where, Text]) -> _Found | None:
        """Where `term` is found best in a recording: as `part`, else as a misspelled word."""
        for where in sorted(fields):
            word = fields[where].find(part)
            if word is not None:
                return _Found(0, where, word)
        best: _Found | None = None
        for where in sorted(fields):
            text = fields[where]
            for candidate, typos in self.candidates(term).items():
                word = text.find(f" {candidate} ") if candidate in text.vocabulary else None
                if word is not None and (best is None or typos < best.typos):
                    best = _Found(typos, where, word)
        return best

    def matches(self, word: str) -> bool:
        spaced = f" {word} "
        return any(part in spaced or word in self.candidates(term) for term, part in self.terms)


def _part(term: str, *, last: bool) -> str:
    """Look for a word inside words; a number as a whole number, but the last as it is typed."""
    if not term.isdigit():
        return term
    return f" {term}" if last else f" {term} "


def search(
    query: str, documents: Iterable[tuple[str, Mapping[Where, Text]]], similar: Similar
) -> list[Hit]:
    """Return the recordings that hold every word of the query, best first.

    Recordings found equally well keep their order. A query without words finds every recording.
    """
    parsed = _Query(query, similar)
    hits: list[Hit] = []
    for run_id, fields in documents:
        found = [parsed.find(term, part, fields) for term, part in parsed.terms]
        if all(f is not None for f in found):
            places = [f for f in found if f is not None]
            hits.append(
                Hit(
                    run_id,
                    typos=sum(f.typos for f in places),
                    places=sum(f.where for f in places),
                    snippet=_snippet(parsed, fields, places),
                )
            )
    return sorted(hits, key=lambda hit: (hit.typos, hit.places))


def _snippet(query: _Query, fields: Mapping[Where, Text], found: list[_Found]) -> Snippet | None:
    shown = next((f for f in found if f.where in _SNIPPETS), None)
    if shown is None:
        return None
    text = fields[shown.where]
    offset = max(0, shown.word - BEFORE)  # a word and the space after it take two characters
    spans = text.spans(offset, shown.word + AFTER)
    hit = shown.word - offset
    first = hit
    while first > 0 and spans[first - 1][0] >= spans[hit][0] - BEFORE:
        first -= 1
    last = hit
    while last < len(spans) - 1 and spans[last + 1][1] <= spans[hit][1] + AFTER:
        last += 1
    start, end = spans[first][0], spans[last][1]
    lead = ELLIPSIS if offset + first > 0 else ""
    trail = ELLIPSIS if offset + last < text.count - 1 else ""
    marks = tuple(
        (word_start - start + len(lead), word_end - start + len(lead))
        for word_start, word_end in spans[first : last + 1]
        if query.matches(_fold_word(text.original[word_start:word_end]))
    )
    body = text.original[start:end].translate(_SPACE)
    return Snippet(lead + body + trail, marks, shown.where)
