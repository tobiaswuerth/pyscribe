# Stored as notes.json in the run folder, apart from recording.json, which the recorder rewrites
# while it records.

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

NoteFormat = Literal["markdown", "text"]
NOTE_SUFFIXES: dict[NoteFormat, str] = {"markdown": ".md", "text": ".txt"}
TITLE_MAX = 200
NAME_TITLE_MAX = 120
"""The longest title in a note's file name, so the path stays short enough for Windows."""
NAME_TITLE_BYTES = 180
"""With its date, a number and the temporary name of an atomic write, the name stays within the
255 bytes (or UTF-16 units) systems allow."""
_HEADING = re.compile(r"#{1,6}[ \t]")
_HEADING_MARK = re.compile(r"^#{1,6}[ \t]+", re.MULTILINE)
_FENCED = re.compile(r"^(```|~~~).*?^\1[ \t]*$", re.MULTILINE | re.DOTALL)
_CODE_SPAN = re.compile(r"(`+).+?\1", re.DOTALL)
_STRONG = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_STRONG_WORDS = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)")
"""Underscores mark emphasis only around whole words: snake__case__names stay as they are."""
_NOT_IN_NAMES = re.compile(r'[<>:"/\\|?*#^\[\]\u200e\u200f\u202a-\u202e\u2066-\u2069]')
"""Characters Windows refuses in file names, those that break Obsidian's links to a note, and the
direction marks that would show a name reversed."""
_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_RECORDING = re.compile(r'^recording: (".*")$', re.MULTILINE)


def clean_title(title: str) -> str:
    one_line = " ".join(title.split())
    return "".join(c for c in one_line if unicodedata.category(c) != "Cc")


class Summary(BaseModel):
    model_config = STORED

    markdown: str
    model: str
    created: datetime


class Export(BaseModel):
    model_config = STORED

    folder: str
    format: NoteFormat = "markdown"
    at: datetime


class RunNotes(BaseModel):
    model_config = STORED

    version: Literal[1] = 1
    title: str | None = None
    summary: Summary | None = None
    archived: bool = False
    exported: Export | None = None


def note_file_name(title: str, created: datetime, note_format: NoteFormat = "markdown") -> str:
    words = _NOT_IN_NAMES.sub(" ", clean_title(title)).split()
    cut = " ".join(words)[:NAME_TITLE_MAX].encode("utf-8", "surrogatepass")[:NAME_TITLE_BYTES]
    name = cut.decode("utf-8", "ignore").rstrip(" .")  # a character cut in two is dropped
    stamp = created.astimezone().strftime("%Y%m%d")
    suffix = NOTE_SUFFIXES[note_format]
    return f"{stamp} - {name}{suffix}" if name else f"{stamp}{suffix}"


def numbered_note(name: str, number: int) -> str:
    return f"{name.removesuffix('.md')} ({number}).md"


def note_recording(text: str) -> str | None:
    front = _FRONT_MATTER.match(text)
    found = _RECORDING.search(front[1]) if front else None
    if found is None:
        return None
    try:
        return str(json.loads(found[1]))
    except json.JSONDecodeError:
        return None


def _yaml(text: str) -> str:
    # A JSON string literal is valid YAML.
    return json.dumps(text, ensure_ascii=False)


def _summary_section(markdown: str) -> str:
    text = markdown.strip()
    return text if _HEADING.match(text) else "## Summary\n\n" + text


def markdown_note(
    *, title: str, info: RunInfo, transcript: Transcript | None, summary: Summary | None
) -> str:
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


def _plain_words(text: str) -> str:
    return _STRONG_WORDS.sub(r"\1", _STRONG.sub(r"\1", text))


def _plain_prose(markdown: str) -> str:
    text, parts, at = _HEADING_MARK.sub("", markdown), [], 0
    for code in _CODE_SPAN.finditer(text):
        parts += [_plain_words(text[at : code.start()]), code.group()]
        at = code.end()
    return "".join([*parts, _plain_words(text[at:])])


def _plain(markdown: str) -> str:
    parts, at = [], 0
    for fenced in _FENCED.finditer(markdown):
        parts += [_plain_prose(markdown[at : fenced.start()]), fenced.group()]
        at = fenced.end()
    return "".join([*parts, _plain_prose(markdown[at:])])


def text_note(
    *, title: str, info: RunInfo, transcript: Transcript | None, summary: Summary | None
) -> str:
    title = clean_title(title)
    when = info.created.astimezone().strftime("%d %b %Y, %H:%M")
    parts = [f"{title}\n{when} \u00b7 {format_duration(info.duration_s)}"]
    if summary is not None:
        parts.append(_plain(_summary_section(summary.markdown)))
    if transcript is None:
        parts.append("Transcript\n\nNot transcribed yet.")
    else:
        lines = [
            f"{u.speaker} \u00b7 {format_timestamp(u.start)}\n{u.text}"
            for u in transcript.utterances
        ]
        parts.append("Transcript\n\n" + "\n\n".join(lines))
    return "\n\n".join(parts) + "\n"
