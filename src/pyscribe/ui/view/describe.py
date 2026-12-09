"""How the window words a recording, the recorder's clock, folders and a device's marker."""

import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState
from pyscribe.domain.notes import SUMMARY_MODELS
from pyscribe.domain.search import Snippet
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.domain.transcript import format_duration
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.ui.control.views import RunView
from pyscribe.ui.formatting import count_label, format_created

_MODEL_NAMES: dict[str, str] = dict(SUMMARY_MODELS.items())
DEVICE_LABELS = {ComputeDevice.CUDA: "Graphics card (GPU)", ComputeDevice.CPU: "Processor (CPU)"}


def when(view: RunView) -> str:
    if view.info is None:
        return view.id
    parts = [] if view.title_is_date else [format_created(view.info.created)]
    if view.recording is None:  # a running recording's length is the header clock
        parts.append(format_duration(view.info.duration_s))
    return " · ".join(parts) or "In progress"


def counts(view: RunView) -> str | None:
    """Words and speakers of the saved transcript, as its status keeps them; None without."""
    counted = view.status.counts if view.status else None
    if counted is None:
        return None
    return f"{count_label(counted.words, 'word')} · {count_label(counted.speakers, 'speaker')}"


def meta(view: RunView) -> str:
    if view.info is None:
        return view.id
    if view.info.source == "import":
        source = "imported from " + ", ".join(t.device_name for t in view.info.tracks)
    else:
        source = ", ".join(t.label for t in view.info.tracks)
    parts = [format_created(view.info.created)]
    if view.recording is None:
        parts.append(format_duration(view.info.duration_s))
    parts.append(source)
    if view.status is not None and view.status.state is JobState.DONE and view.status.model:
        parts.append(view.status.model)
    if view.info.audio_deleted:
        parts.append("audio deleted")
    return " · ".join(parts)


def clock_text(status: RecorderStatus) -> str:
    if status.state is RecorderState.IDLE:
        return ""
    if status.error is not None:
        prefix = "STOPPED"
    else:
        prefix = "PAUSED" if status.state is RecorderState.PAUSED else "REC"
    return f"{prefix} {format_duration(status.elapsed_s)}"


def device_choices(current: ComputeDevice) -> dict[ComputeDevice, str]:
    """Offer the graphics card unless this computer can never have one (a Mac)."""
    if sys.platform == "darwin" and current is not ComputeDevice.CUDA:
        return {ComputeDevice.CPU: DEVICE_LABELS[ComputeDevice.CPU]}
    return dict(DEVICE_LABELS)


def device_marker(device_id: str) -> str:
    """Test marker for a device row; markers are space-separated, so device names are folded."""
    return "device-" + re.sub(r"\W+", "_", device_id)


def folder_labels(folders: Sequence[Path]) -> list[str]:
    """Name folders by their names, with their parent's where two share one."""
    names = Counter(folder.name for folder in folders)
    return [
        f"{folder.parent.name}/{folder.name}"
        if names[folder.name] > 1
        else folder.name or str(folder)
        for folder in folders
    ]


def credited(credit: str) -> str:
    """Name what wrote a summary, as it keeps it: Claude's model by its name, a tool as it is."""
    return _MODEL_NAMES.get(credit, credit)


def summarizer_name(choice: SummaryChoice) -> str:
    return credited(choice.credit())


def snippet_parts(snippet: Snippet) -> list[tuple[str, bool]]:
    """Split a snippet into its text and the words found in it, in order: (text, found)."""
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
