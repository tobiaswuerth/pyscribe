import html
import math

from pyscribe.domain.jobs import STARTING, JobStatus
from pyscribe.domain.transcript import Transcript, format_duration
from pyscribe.ui.theme import SPEAKER_COLOURS

_HOUR_S = 3600
_MINUTE_S = 60


def remaining_figure(seconds: float) -> str:
    if seconds < _MINUTE_S:
        return "less than a minute"
    hours, minutes = divmod(math.floor(seconds / _MINUTE_S + 0.5), 60)
    if not hours:
        return f"{minutes} min"
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def remaining_text(seconds: float) -> str:
    estimate = "" if seconds < _MINUTE_S else "about "
    return f"{estimate}{remaining_figure(seconds)} left"


def percent(fraction: float) -> str:
    # Rounded down, so that 100% means done; first to a millionth, so that 0.29 stays 29%.
    shown = math.floor(round(fraction * 100, 6))
    return f"{min(shown, 99) if fraction < 1 else shown}%"


def _stage_parts(status: JobStatus) -> list[str]:
    fraction = status.progress if status.stage_progress is None else status.stage_progress
    shown = [percent(fraction)] if fraction > 0 else []
    return [status.stage or STARTING, *shown]


def stage_text(status: JobStatus) -> str:
    left = [] if status.remaining_s is None else [remaining_text(status.remaining_s)]
    return " \u00b7 ".join([*_stage_parts(status), *left])


_NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def number_word(number: int) -> str:
    return _NUMBER_WORDS[number] if 0 <= number < len(_NUMBER_WORDS) else str(number)


def count_label(count: int, noun: str) -> str:
    return f"{count:,} {noun}" + ("" if count == 1 else "s")


_BYTE_UNITS = ("B", "kB", "MB", "GB", "TB")
_BYTE_STEP = 1000


def format_bytes(size: int) -> str:
    value, unit = float(size), 0
    while round(value, 1) >= _BYTE_STEP and unit < len(_BYTE_UNITS) - 1:
        value /= _BYTE_STEP
        unit += 1
    return f"{size} B" if unit == 0 else f"{value:.1f} {_BYTE_UNITS[unit]}"


def transcript_html(transcript: Transcript) -> str:
    # One element keeps hour-long transcripts fast.
    colours: dict[str, int] = {}
    rows = []
    for u in transcript.utterances:
        colour = colours.setdefault(u.speaker, len(colours) % SPEAKER_COLOURS)
        rows.append(
            f'<div class="utt"><span class="ts">{format_duration(u.start)}</span>'
            f'<span class="spk spk-{colour}">{html.escape(u.speaker)}</span>'
            f'<span class="txt">{html.escape(u.text)}</span></div>'
        )
    return "".join(rows)
