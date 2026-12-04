"""Decoding any audio file to the 16 kHz mono float32 the models expect.

PyAV is used rather than soundfile because it also reads FLAC files whose writer was killed (no
length in the header) and every format a user might import (mp3, m4a, mp4, ogg, ...).
"""

import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final

import av
import numpy as np
import numpy.typing as npt

SAMPLE_RATE: Final = 16_000
Audio = npt.NDArray[np.float32]
logger = logging.getLogger(__name__)


class AudioDecodeError(RuntimeError):
    pass


def decode_mono_16k(path: Path) -> Audio:
    """Decode a whole file into one array (see `_decoded_chunks`)."""
    chunks = list(_decoded_chunks(path))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def _decoded_chunks(path: Path) -> Iterator[Audio]:
    """Decode a file packet by packet.

    A recording killed mid-write ends in a partial frame; that packet is dropped (and logged)
    instead of losing the whole file.
    """
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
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
    except av.FFmpegError as error:
        msg = f"Cannot decode {path}: {error}"
        raise AudioDecodeError(msg) from error
    if damaged:
        logger.warning("Skipped %d damaged audio packet(s) in %s", damaged, path)


def mix_down(tracks: Iterable[Audio]) -> Audio:
    """Overlay tracks that start together; scaled down only if the sum would clip.

    Tracks are added one at a time, so a long multi-track recording needs memory for the mix plus
    one track, not for all of them at once.
    """
    mixed = np.zeros(0, dtype=np.float32)
    for track in tracks:
        if len(track) > len(mixed):
            mixed = np.pad(mixed, (0, len(track) - len(mixed)))
        mixed[: len(track)] += track
    peak = float(np.abs(mixed).max(initial=0.0))
    if peak > 1.0:
        mixed /= peak
    return mixed


def probe(path: Path) -> tuple[float, int]:
    """Duration in seconds and sample rate, from the container header when it has one."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                msg = f"{path.name} contains no audio stream."
                raise AudioDecodeError(msg)
            stream = container.streams.audio[0]
            rate = int(stream.rate or 0)
            if container.duration:
                return container.duration / av.time_base, rate
    except av.FFmpegError as error:
        msg = f"Cannot read {path}: {error}"
        raise AudioDecodeError(msg) from error
    return _decoded_samples(path) / SAMPLE_RATE, rate


def decoded_duration(path: Path) -> float:
    """Exact duration by decoding; works for truncated files whose headers lie."""
    return _decoded_samples(path) / SAMPLE_RATE


def _decoded_samples(path: Path) -> int:
    """Count the samples while decoding, so a long recording never sits in memory."""
    return sum(len(chunk) for chunk in _decoded_chunks(path))


def _samples(frame: av.AudioFrame) -> Audio:
    return np.asarray(frame.to_ndarray(), dtype=np.float32).reshape(-1)
