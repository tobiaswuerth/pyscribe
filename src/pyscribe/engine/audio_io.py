# PyAV is used rather than soundfile because it also reads FLAC files whose writer was killed (no
# length in the header) and every format a user might import (mp3, m4a, mp4, ogg, ...).

import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Final

import av
import numpy as np
import numpy.typing as npt

SAMPLE_RATE: Final = 16_000
SAMPLE_BYTES = 4
MOST_DECODED_PER_FILE_BYTE = 8
"""An MP3 at 64 kbit/s decodes to 8 times its size. A header that states more may lie, and is not
trusted with the memory: the file is decoded in pieces, joined at the end."""
Audio = npt.NDArray[np.float32]
_CLEANED_AT_ONCE = 60 * SAMPLE_RATE
logger = logging.getLogger(__name__)


class AudioDecodeError(RuntimeError):
    pass


class HaltedError(RuntimeError):
    pass


def _never() -> bool:
    return False


def decode_mono_16k(path: Path, *, halted: Callable[[], bool] = _never) -> Audio:
    # Filled in place, as long as the file states: chunks joined at the end need twice a long
    # track's memory for a moment, which is left to a file that holds more than it states.
    decoded = np.empty(_stated_samples(path), dtype=np.float32)
    filled, beyond = 0, list[Audio]()
    for chunk in decoded_chunks(path):
        if halted():
            raise HaltedError
        room = min(len(chunk), len(decoded) - filled)
        decoded[filled : filled + room] = chunk[:room]
        filled += room
        if room < len(chunk):
            beyond.append(chunk[room:])
    if beyond:
        return np.concatenate([decoded[:filled], *beyond])
    unused = len(decoded) - filled
    return decoded[:filled] if unused <= SAMPLE_RATE else decoded[:filled].copy()


def _stated_samples(path: Path) -> int:
    try:
        with av.open(str(path)) as container:
            duration, size = container.duration, container.size
    except av.FFmpegError:
        return 0  # decoding the file says what is wrong with it
    if duration is None or size is None:
        return 0
    stated = round(duration * SAMPLE_RATE / av.time_base)
    return stated if stated * SAMPLE_BYTES <= size * MOST_DECODED_PER_FILE_BYTE else 0


def decoded_chunks(path: Path, rate: int = SAMPLE_RATE) -> Iterator[Audio]:
    # A recording killed mid-write ends in a partial frame; that packet is dropped (and logged)
    # instead of losing the whole file.
    resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
    damaged = 0
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                msg = f"{path.name} contains no audio stream."
                raise AudioDecodeError(msg)
            for packet in container.demux(audio=0):
                try:
                    frames = packet.decode()
                except av.InvalidDataError:
                    damaged += 1
                    continue
                for frame in frames:
                    yield from (_samples(out) for out in resampler.resample(frame))
            yield from (_samples(out) for out in resampler.resample(None))
    except (av.FFmpegError, ValueError) as error:  # PyAV's own, for a codec it cannot set up
        msg = f"Cannot decode {path}: {error}"
        raise AudioDecodeError(msg) from error
    if damaged:
        logger.warning("Skipped %d damaged audio packet(s) in %s", damaged, path)


def read_mixed(
    paths: Sequence[Path],
    skipped: Callable[[Path, AudioDecodeError], None],
    *,
    halted: Callable[[], bool] = _never,
) -> Audio:
    # A track that a crash left with a damaged header is skipped, so the other tracks of the
    # recording are not lost with it; if none can be read, this fails.
    unreadable: list[AudioDecodeError] = []

    def readable() -> Iterator[Audio]:
        for path in paths:
            try:
                yield decode_mono_16k(path, halted=halted)
            except AudioDecodeError as error:
                skipped(path, error)
                unreadable.append(error)

    audio = mix_down(readable())
    if unreadable and len(unreadable) == len(paths):
        raise unreadable[0]
    return audio


def finite(audio: Audio) -> Audio:
    # A file of floats can hold samples that are no number; one spoils whatever is computed of it.
    for start in range(0, len(audio), _CLEANED_AT_ONCE):
        part = audio[start : start + _CLEANED_AT_ONCE]
        np.nan_to_num(part, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    return audio


def mix_down(tracks: Iterable[Audio]) -> Audio:
    # Tracks are added one at a time, so a long multi-track recording needs memory for the mix plus
    # one track, not for all of them at once.
    mixed = np.zeros(0, dtype=np.float32)
    for track in tracks:
        if len(track) > len(mixed):
            mixed = np.pad(mixed, (0, len(track) - len(mixed)))
        mixed[: len(track)] += track
        del track  # before the next one is decoded
    finite(mixed)
    peak = max(float(mixed.max(initial=0.0)), -float(mixed.min(initial=0.0)))
    if peak > 1.0:
        mixed /= peak
    return mixed


def probe(path: Path) -> tuple[float, int]:
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                msg = f"{path.name} contains no audio stream."
                raise AudioDecodeError(msg)
            codec = _codec(container.streams.audio[0])
            if codec is None:
                msg = f"{path.name} is in an audio format PyScribe cannot read."
                raise AudioDecodeError(msg)
            rate = int(codec.rate or 0)
            if container.duration:
                return container.duration / av.time_base, rate
    except av.FFmpegError as error:
        msg = f"Cannot read {path}: {error}"
        raise AudioDecodeError(msg) from error
    return _decoded_samples(path) / SAMPLE_RATE, rate


def _codec(stream: av.AudioStream) -> av.AudioCodecContext | None:
    return stream.codec_context  # typed as always there, which an unknown format is not


def decoded_duration(path: Path) -> float:
    """Works for truncated files whose headers lie."""
    return _decoded_samples(path) / SAMPLE_RATE


def _decoded_samples(path: Path) -> int:
    # Counted while decoding, so a long recording never sits in memory.
    return sum(len(chunk) for chunk in decoded_chunks(path))


def _samples(frame: av.AudioFrame) -> Audio:
    return np.asarray(frame.to_ndarray(), dtype=np.float32).reshape(-1)
