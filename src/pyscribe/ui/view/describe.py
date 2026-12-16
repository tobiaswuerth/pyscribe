import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pyscribe.domain.runs import RunInfo, TrackKind
from pyscribe.domain.search import Snippet
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.ui.control.views import RunView

_MODEL_NAMES: dict[str, str] = {
    "haiku": "Claude Haiku",
    "sonnet": "Claude Sonnet",
    "opus": "Claude Opus",
}
DEVICE_LABELS = {ComputeDevice.CUDA: "Graphics card (GPU)", ComputeDevice.CPU: "Processor (CPU)"}


def short_date(created: datetime, *, year: int) -> str:
    local = created.astimezone()
    return local.strftime("%d %b, %H:%M" if local.year == year else "%d %b %Y, %H:%M").lstrip("0")


def shown_title(view: RunView, *, year: int) -> str:
    if view.title_is_date and view.info is not None:
        return short_date(view.info.created, year=year)
    return view.title


def when(view: RunView, *, year: int) -> str:
    if view.info is None:
        return view.id
    return short_date(view.info.created, year=year)


def sources(info: RunInfo) -> str:
    kinds = Counter(track.kind for track in info.tracks)
    names = [
        "Microphone" if kinds[TrackKind.INPUT] == 1 else f"{kinds[TrackKind.INPUT]} microphones",
        "System audio",
    ]
    shown = [
        name
        for name, kind in zip(names, (TrackKind.INPUT, TrackKind.OUTPUT), strict=True)
        if kinds[kind]
    ]
    files = [track.device_name for track in info.tracks if track.kind is TrackKind.FILE]
    return ", ".join([*shown, *files])


def deletion_text(due: datetime | None, *, waits_for_summary: bool, now: datetime) -> str:
    if due is None:
        return "After the summary" if waits_for_summary else "Kept"
    days = math.ceil((due - now).total_seconds() / 86400)
    if days <= 0:
        return "Deleted soon"
    return "Automatic tomorrow" if days == 1 else f"Automatic in {days} days"


def device_choices(
    current: ComputeDevice, *, platform: str = sys.platform
) -> dict[ComputeDevice, str]:
    """Offer the graphics card unless this computer can never have one (a Mac)."""
    if platform == "darwin" and current is not ComputeDevice.CUDA:
        return {ComputeDevice.CPU: DEVICE_LABELS[ComputeDevice.CPU]}
    return dict(DEVICE_LABELS)


def device_marker(device_id: str) -> str:
    # Markers are space-separated, so device names are folded.
    return "device-" + re.sub(r"\W+", "_", device_id)


def folder_labels(folders: Sequence[Path]) -> list[str]:
    depths = [1] * len(folders)
    while True:
        labels = [_folder_label(f, depth) for f, depth in zip(folders, depths, strict=True)]
        shared = Counter(labels)
        deeper = [
            i
            for i, label in enumerate(labels)
            if shared[label] > 1 and depths[i] < len(folders[i].parts)
        ]
        if not deeper:
            return labels
        for i in deeper:
            depths[i] += 1


def _folder_label(folder: Path, depth: int) -> str:
    parts = folder.parts
    return str(folder) if depth >= len(parts) else "/".join(parts[-depth:])


def credited(credit: str) -> str:
    return _MODEL_NAMES.get(credit, credit)


def summarizer_name(choice: SummaryChoice) -> str:
    return credited(choice.credit())


def snippet_parts(snippet: Snippet) -> list[tuple[str, bool]]:
    parts: list[tuple[str, bool]] = []
    at = 0
    for start, end in snippet.marks:
        if start > at:
            parts.append((snippet.text[at:start], False))
        parts.append((snippet.text[start:end], True))
        at = end
    if at < len(snippet.text):
        parts.append((snippet.text[at:], False))
    return parts
