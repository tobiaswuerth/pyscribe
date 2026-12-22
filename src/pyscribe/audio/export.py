"""A recording's audio as one file: its tracks mixed, the parts excluded left out.

Mixed a block at a time, so an hours-long recording needs memory for a few seconds of each track,
and kept at the rate of its best track, not the rate the models listen at.
"""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf

from pyscribe.domain.cuts import Cut
from pyscribe.domain.runs import TrackInfo
from pyscribe.engine.audio_io import Audio, AudioDecodeError, decoded_chunks, finite

BLOCK_S = 10
MP3_RATES = (8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000)
type Skipped = Callable[[Path, AudioDecodeError], None]


def export_rate(tracks: Sequence[TrackInfo]) -> int:
    best = max((track.sample_rate for track in tracks), default=MP3_RATES[-1])
    return next((rate for rate in MP3_RATES if rate >= best), MP3_RATES[-1])


class _Blocks:
    def __init__(self, path: Path, rate: int, skipped: Skipped) -> None:
        self._path = path
        self._chunks: Iterator[Audio] | None = decoded_chunks(path, rate)
        self._skipped = skipped
        self._held: list[Audio] = []
        self._count = 0
        self.error: AudioDecodeError | None = None

    def take(self, count: int) -> Audio:
        while self._count < count and self._chunks is not None:
            try:
                chunk = next(self._chunks)
            except StopIteration:
                self._chunks = None
            except AudioDecodeError as error:
                self._skipped(self._path, error)
                self._chunks, self.error = None, error
            else:
                self._held.append(chunk)
                self._count += len(chunk)
        joined = np.concatenate(self._held) if self._held else np.zeros(0, dtype=np.float32)
        self._held = [joined[count:]] if len(joined) > count else []
        self._count = max(0, len(joined) - count)
        return joined[:count]


def _kept(block: Audio, first: int, cuts: Sequence[tuple[int, int]]) -> Iterator[Audio]:
    at = first
    for start, end in cuts:
        yield block[at - first : max(at, start) - first]
        at = max(at, end)
    yield block[at - first :]


def mixed_blocks(paths: Sequence[Path], *, rate: int, skipped: Skipped) -> Iterator[Audio]:
    tracks = [_Blocks(path, rate, skipped) for path in paths]
    while parts := [part for track in tracks if len(part := track.take(BLOCK_S * rate))]:
        mixed = np.zeros(max(len(part) for part in parts), dtype=np.float32)
        for part in parts:
            mixed[: len(part)] += part
        yield np.clip(finite(mixed), -1.0, 1.0, out=mixed)
    errors = [track.error for track in tracks]
    if errors and errors[0] is not None and all(errors):
        raise errors[0]


def write_mix(
    paths: Sequence[Path], cuts: Sequence[Cut], out: BinaryIO, *, rate: int, skipped: Skipped
) -> None:
    spans = [(round(cut.start_s * rate), round(cut.end_s * rate)) for cut in cuts]
    first = written = 0
    with sf.SoundFile(out, "w", samplerate=rate, channels=1, format="MP3") as sound:
        for mixed in mixed_blocks(paths, rate=rate, skipped=skipped):
            for kept in _kept(mixed, first, spans):
                sound.write(kept)
                written += len(kept)
            first += len(mixed)
        if not first:
            msg = "The tracks hold no audio to save."
            raise AudioDecodeError(msg)
        if not written:
            msg = "The parts excluded leave none of the audio to save."
            raise AudioDecodeError(msg)
