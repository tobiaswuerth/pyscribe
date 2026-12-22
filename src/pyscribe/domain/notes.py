# Stored as notes.json in the run folder, apart from recording.json, which the recorder rewrites
# while it records.

import json
import re
import unicodedata
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from pyscribe.domain.formats import STORED, StoredTime, storable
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
AUDIO_SUFFIX = ".mp3"
TITLE_MAX = 200
NAME_TITLE_MAX = 120
"""The longest title in a note's file name, so the path stays short enough for Windows."""
NAME_TITLE_BYTES = 180
"""With its date, a number and the temporary name of an atomic write, the name stays within the
255 bytes (or UTF-16 units) systems allow."""
_HEADING = re.compile(r"#{1,6}[ \t]")
_HEADING_MARK = re.compile(r"^#{1,6}[ \t]+", re.MULTILINE)
_FENCED = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,}).*?(?:^[ \t]*(?P=fence)[`~]*[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
"""A fence closes with one at least as long as itself, or with the text."""
_KEPT = re.compile(r"(`+)(?:(?!\n[ \t]*\n).)+?\1|https?://(?:\S*[^\s*_]|\S)", re.DOTALL)
"""Code spans and web addresses; a code span ends with its paragraph, so a lone backtick quotes
nothing after it."""
_STRONG = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|(\*\*(?=\S).*)")
"""What nothing on its line closes is taken with the rest of the line, where nothing closes either:
looking again from each mark would take the square of the line's length."""
_STRONG_WORDS = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)|((?<!\w)__(?=\S).*)")
"""Underscores mark emphasis only around whole words: snake__case__names stay as they are."""
_EMPHASIS = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
"""Not between digits or before a space, so that 2*3*4 and a '* ' list stay as they are."""
_EMPHASIS_WORDS = re.compile(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)")
_NOT_IN_NAMES = re.compile(r'[<>:"/\\|?*#^\[\]\u200e\u200f\u202a-\u202e\u2066-\u2069]')
"""Characters Windows refuses in file names, those that break Obsidian's links to a note, and the
direction marks that would show a name reversed."""
_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_RECORDING = re.compile(r'^recording: (?:(".*")|([\w-]+))$', re.MULTILINE)
"""Without quotes once Obsidian has written the properties anew."""


def format_created(created: datetime) -> str:
    return created.astimezone().strftime("%d %b %Y, %H:%M")


def clean_title(title: str) -> str:
    one_line = " ".join(storable(title).split())
    return "".join(c for c in one_line if unicodedata.category(c) != "Cc")


class Summary(BaseModel):
    model_config = STORED

    markdown: str
    model: str
    created: StoredTime


class Export(BaseModel):
    model_config = STORED

    folder: str
    format: NoteFormat = "markdown"
    file: str
    at: StoredTime


EXPORTS_KEPT = 16


USER_NOTES_MAX = 200_000
"""A long chat of a meeting fits; a summarizer reads it beside the transcript."""


class RunNotes(BaseModel):
    model_config = STORED

    version: Literal[1] = 1
    title: str | None = None
    summary: Summary | None = None
    archived: bool = False
    exports: tuple[Export, ...] = ()
    """The notes saved, the latest last; one per file."""
    user_notes: str = ""

    @property
    def exported(self) -> Export | None:
        return self.exports[-1] if self.exports else None

    def with_export(self, export: Export) -> "RunNotes":
        others = tuple(
            e for e in self.exports if (e.folder, e.file) != (export.folder, export.file)
        )
        return self.model_copy(update={"exports": (*others, export)[-EXPORTS_KEPT:]})


def note_file_name(title: str, created: datetime, note_format: NoteFormat = "markdown") -> str:
    return _file_name(title, created, NOTE_SUFFIXES[note_format])


def audio_file_name(title: str, created: datetime) -> str:
    return _file_name(title, created, AUDIO_SUFFIX)


def _file_name(title: str, created: datetime, suffix: str) -> str:
    words = _NOT_IN_NAMES.sub(" ", clean_title(title)).split()
    cut = " ".join(words)[:NAME_TITLE_MAX].encode()[:NAME_TITLE_BYTES]
    name = cut.decode("utf-8", "ignore").rstrip(" .")  # a character cut in two is dropped
    stamp = created.astimezone().strftime("%Y%m%d")
    return f"{stamp} - {name}{suffix}" if name else f"{stamp}{suffix}"


def numbered_note(name: str, number: int) -> str:
    stem, dot, suffix = name.rpartition(".")
    return f"{stem} ({number}){dot}{suffix}"


def note_recording(text: str) -> str | None:
    front = _FRONT_MATTER.match(text)
    found = _RECORDING.search(front[1]) if front else None
    if found is None:
        return None
    if found[2] is not None:
        return found[2]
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
    for marks in (_STRONG, _STRONG_WORDS):
        text = marks.sub(r"\1\2", text)
    for marks in (_EMPHASIS, _EMPHASIS_WORDS):
        text = marks.sub(r"\1", text)
    return text


def _plain_prose(markdown: str) -> str:
    # What is kept waits behind a mark the text does not hold, so that the marks around it pair.
    mark = next(chr(code) for code in range(0xE000, 0xF900) if chr(code) not in markdown)
    kept: list[str] = []

    def keep(found: re.Match[str]) -> str:
        kept.append(found.group())
        return f"{mark}{len(kept) - 1}{mark}"

    text = _plain_words(_HEADING_MARK.sub("", _KEPT.sub(keep, markdown)))
    return re.sub(f"{mark}(\\d+){mark}", lambda found: kept[int(found[1])], text)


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
    parts = [f"{title}\n{format_created(info.created)} \u00b7 {format_duration(info.duration_s)}"]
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
