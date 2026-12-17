import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from datetime import datetime
from fractions import Fraction

from pydantic import BaseModel, field_validator

from pyscribe.domain.cuts import Cut, Cuts, cut_at
from pyscribe.domain.formats import STORED


class _Frozen(BaseModel):
    model_config = STORED


class Word(_Frozen):
    start: float
    end: float
    text: str


class AudioStamp(_Frozen):
    """A track file as it was when its words were recognized: a changed file has other words."""

    file: str
    size: int
    modified_ns: int


class Recognition(_Frozen):
    """Words a model recognized in a recording, kept until its transcript is saved."""

    model: str
    language: str
    audio: tuple[AudioStamp, ...]
    words: tuple[Word, ...]
    cuts: Cuts = ()
    """Silent while the words were recognized."""

    @field_validator("words")
    @classmethod
    def _finite_times(cls, words: tuple[Word, ...]) -> tuple[Word, ...]:
        if not all(math.isfinite(w.start) and math.isfinite(w.end) for w in words):
            msg = "Word times must be numbers; NaN and infinity cannot be stored."
            raise ValueError(msg)
        return words


class SpeakerTurn(_Frozen):
    start: float
    end: float
    speaker: str


class Utterance(_Frozen):
    start: float
    end: float
    speaker: str
    text: str


class Transcript(_Frozen):
    utterances: tuple[Utterance, ...]
    model: str
    language: str
    job_started_at: datetime | None = None
    """Tells a restart whose transcript this is."""


def kept_transcript(transcript: Transcript, cuts: Sequence[Cut]) -> Transcript:
    # A line goes when its middle is cut: most of what was said in it then was.
    if not cuts:
        return transcript
    kept = tuple(u for u in transcript.utterances if cut_at(cuts, (u.start + u.end) / 2) is None)
    return transcript.model_copy(update={"utterances": kept})


def word_count(transcript: Transcript) -> int:
    return sum(len(u.text.split()) for u in transcript.utterances)


def speaker_count(transcript: Transcript) -> int:
    return len({u.speaker for u in transcript.utterances})


def assign_speakers(words: Sequence[Word], turns: Sequence[SpeakerTurn]) -> list[str | None]:
    # Ties go to the earlier turn, then the smaller speaker name, so results are deterministic.
    # Times are compared exactly, as fractions: float subtraction could round two different
    # distances to one value.
    if not turns:
        return [None] * len(words)
    index = _TurnIndex(turns)
    return [index.speaker_for(word) for word in words]


class _TurnIndex:
    """Sorted by start, so each word only compares the few turns that can win."""

    def __init__(self, turns: Sequence[SpeakerTurn]) -> None:
        self.turns = sorted(turns, key=lambda t: (t.start, t.end, t.speaker))
        self.starts = [t.start for t in self.turns]
        # latest[i]: among turns[0..i], the one ending last (ties: earlier start, smaller name).
        self.latest: list[SpeakerTurn] = []
        for turn in self.turns:
            best = self.latest[-1] if self.latest else turn
            self.latest.append(min(best, turn, key=lambda t: (-t.end, t.start, t.speaker)))
        self.reach = [t.end for t in self.latest]

    def speaker_for(self, word: Word) -> str:
        first = bisect_left(self.starts, word.start)
        after = bisect_right(self.starts, word.end)
        candidates = self.turns[first:after]
        if first > 0:
            # Of the turns starting before the word, the one ending last overlaps it most; if
            # several cover it to its end, the first of them to start wins.
            candidates.append(self.latest[first - 1])
            if self.reach[first - 1] >= word.end:
                candidates += self._starting_with(bisect_left(self.reach, word.end), first)
        if after < len(self.turns):
            candidates += self._starting_with(after, len(self.turns))

        word_start, word_end = Fraction(word.start), Fraction(word.end)

        def rank(t: SpeakerTurn) -> tuple[Fraction, Fraction, float, str]:
            start, end = Fraction(t.start), Fraction(t.end)
            overlap = max(min(word_end, end) - max(word_start, start), Fraction(0))
            distance = max(start - word_end, word_start - end, Fraction(0))
            return (-overlap, distance, t.start, t.speaker)

        return min(candidates, key=rank).speaker

    def _starting_with(self, index: int, stop: int) -> list[SpeakerTurn]:
        start = self.turns[index].start
        end = bisect_right(self.starts, start, index, stop)
        return self.turns[index:end]


def build_utterances(
    words: Sequence[Word], speakers: Sequence[str | None], *, max_gap: float = 1.5
) -> list[Utterance]:
    labels = _speaker_labels(speakers)
    utterances: list[Utterance] = []
    current: list[Word] = []
    current_label = ""
    for word, speaker in zip(words, speakers, strict=True):
        text = word.text.strip()
        if not text:
            continue
        label = labels[speaker]
        if current and (label != current_label or word.start - current[-1].end > max_gap):
            utterances.append(_utterance(current, current_label))
            current = []
        current.append(word.model_copy(update={"text": text}))
        current_label = label
    if current:
        utterances.append(_utterance(current, current_label))
    return utterances


def _speaker_labels(speakers: Iterable[str | None]) -> dict[str | None, str]:
    order = list(dict.fromkeys(s for s in speakers if s is not None))
    labels: dict[str | None, str] = {None: "Speaker 1"}
    labels.update({s: f"Speaker {i}" for i, s in enumerate(order, start=1)})
    return labels


def _utterance(words: Sequence[Word], speaker: str) -> Utterance:
    return Utterance(
        start=words[0].start,
        end=words[-1].end,
        speaker=speaker,
        text=" ".join(w.text for w in words),
    )


def format_duration(seconds: float) -> str:
    total = max(int(seconds), 0)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def format_transcript(transcript: Transcript) -> str:
    return "".join(
        f"[{format_timestamp(u.start)}] {u.speaker}: {u.text}\n" for u in transcript.utterances
    )
