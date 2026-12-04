"""What a user adds to a run (title, summary) and the run as a Markdown note.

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
from pyscribe.domain.transcript import Transcript, format_duration, format_timestamp

SummaryModel = Literal["haiku", "sonnet"]
"""Claude model aliases offered for summaries."""
SUMMARY_MODELS: dict[SummaryModel, str] = {
    "haiku": "Claude Haiku (fast)",
    "sonnet": "Claude Sonnet (more thorough)",
}
TITLE_MAX = 200
_HEADING = re.compile(r"#{1,6}[ \t]")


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


def word_count(transcript: Transcript) -> int:
    return sum(len(u.text.split()) for u in transcript.utterances)


def speaker_count(transcript: Transcript) -> int:
    return len({u.speaker for u in transcript.utterances})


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
