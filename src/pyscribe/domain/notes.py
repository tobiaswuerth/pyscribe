"""What a user adds to a run (title, summary, archived) and the run as a Markdown note.

Stored as notes.json in the run folder, apart from recording.json, which the recorder rewrites
while it records.
"""

import json
import re
import unicodedata
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from pyscribe.domain.formats import STORED
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import (
    Transcript,
    format_duration,
    format_timestamp,
    speaker_count,
    word_count,
)

SummaryModel = Literal["haiku", "sonnet"]
"""Claude model aliases offered for summaries."""
SUMMARY_MODELS: dict[SummaryModel, str] = {
    "haiku": "Claude Haiku (fast)",
    "sonnet": "Claude Sonnet (more thorough)",
}
TITLE_MAX = 200
NAME_TITLE_MAX = 120
"""The longest title in a note's file name, so the path stays short enough for Windows."""
NAME_TITLE_BYTES = 180
"""The most UTF-8 bytes of title in a note's file name: with its date, a number and the temporary
name of an atomic write, the name stays within the 255 bytes (or UTF-16 units) systems allow."""
_HEADING = re.compile(r"#{1,6}[ \t]")
_NOT_IN_NAMES = re.compile(r'[<>:"/\\|?*#^\[\]\u200e\u200f\u202a-\u202e\u2066-\u2069]')
"""Characters Windows refuses in file names, those that break Obsidian's links to a note, and the
direction marks that would show a name reversed."""
_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_RECORDING = re.compile(r'^recording: (".*")$', re.MULTILINE)


def clean_title(title: str) -> str:
    """Make a title one line of plain text: whitespace collapsed, control characters removed."""
    one_line = " ".join(title.split())
    return "".join(c for c in one_line if unicodedata.category(c) != "Cc")


class Summary(BaseModel):
    model_config = STORED

    markdown: str
    model: str
    created: datetime


class RunNotes(BaseModel):
    model_config = STORED

    version: Literal[1] = 1
    title: str | None = None
    summary: Summary | None = None
    archived: bool = False
    """Left out of the list of recordings unless the archived ones are shown."""


def note_file_name(title: str, created: datetime) -> str:
    """Name a note 'YYYYMMDD - title.md' by the local date, safe on every system and in Obsidian."""
    words = _NOT_IN_NAMES.sub(" ", clean_title(title)).split()
    cut = " ".join(words)[:NAME_TITLE_MAX].encode("utf-8", "surrogatepass")[:NAME_TITLE_BYTES]
    name = cut.decode("utf-8", "ignore").rstrip(" .")  # a character cut in two is dropped
    stamp = created.astimezone().strftime("%Y%m%d")
    return f"{stamp} - {name}.md" if name else f"{stamp}.md"


def numbered_note(name: str, number: int) -> str:
    """Name the note that comes `number`th under one name: 'YYYYMMDD - title (2).md'."""
    return f"{name.removesuffix('.md')} ({number}).md"


def note_recording(text: str) -> str | None:
    """Return the recording a note's front matter names; None for a note PyScribe did not make."""
    front = _FRONT_MATTER.match(text)
    found = _RECORDING.search(front[1]) if front else None
    if found is None:
        return None
    try:
        return str(json.loads(found[1]))
    except json.JSONDecodeError:
        return None


def _yaml(text: str) -> str:
    """Quote a string for YAML front matter: a JSON string literal is valid YAML."""
    return json.dumps(text, ensure_ascii=False)


def _summary_section(markdown: str) -> str:
    """Return the summary as a note section; one that starts with its own heading keeps it."""
    text = markdown.strip()
    return text if _HEADING.match(text) else "## Summary\n\n" + text


def markdown_note(
    *, title: str, info: RunInfo, transcript: Transcript | None, summary: Summary | None
) -> str:
    """Render the run as Markdown with YAML front matter, for Obsidian or any Markdown store."""
    title = clean_title(title)
    front = [
        f"title: {_yaml(title)}",
        f"date: {info.created.isoformat()}",
        f'duration: "{format_duration(info.duration_s)}"',
        f"recording: {_yaml(info.id)}",  # tells this recording's note from others of its name
    ]
    if transcript is not None:
        front += [
            f"speakers: {speaker_count(transcript)}",
            f"words: {word_count(transcript)}",
            f"language: {_yaml(transcript.language)}",
            f"model: {_yaml(transcript.model)}",
        ]
    front.append("tags: [pyscribe, transcript]")
    parts = ["---\n" + "\n".join(front) + "\n---", f"# {title}"]
    if summary is not None:
        parts.append(_summary_section(summary.markdown))
    if transcript is None:
        parts.append("## Transcript\n\nNot transcribed yet.")
    else:
        lines = [
            f"**{u.speaker}** · {format_timestamp(u.start)}\n{u.text}"
            for u in transcript.utterances
        ]
        parts.append("## Transcript\n\n" + "\n\n".join(lines))
    return "\n\n".join(parts) + "\n"
