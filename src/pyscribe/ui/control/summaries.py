"""Summaries written from a recording's transcript, which also title an untitled one."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import TITLE_MAX, RunNotes, Summary, SummaryModel, clean_title
from pyscribe.domain.summaries import SummaryChoice, SummaryTool, model_problem
from pyscribe.domain.transcript import format_transcript
from pyscribe.domain.transcription import LANGUAGES
from pyscribe.storage.settings import Settings
from pyscribe.summary.command_line import split_command
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper, WorkGuard

_SPACE = 0x20
WORD_SLACK = 40
"""The longest end of a title that is dropped to avoid cutting a word in two."""


def _fit(title: str) -> str:
    """Shorten a title to the limit, at a word boundary unless that would drop a lot."""
    if len(title) <= TITLE_MAX:
        return title
    head, space, partial = title[: TITLE_MAX + 1].rpartition(" ")
    return (head if space and len(partial) <= WORD_SLACK else title[:TITLE_MAX]).strip()


def _with_model(settings: Settings, model: str) -> dict[str, str]:
    """Return the models of the tools with the chosen tool's set to `model` ("": its default)."""
    models = dict(settings.summary_tool_models)
    models.pop(settings.summary_tool, None)
    return models | ({settings.summary_tool: model} if model else {})


class Summaries:
    """Has the chosen program summarize transcripts, one summary per recording at a time."""

    def __init__(
        self, services: Services, reader: RunReader, guard: WorkGuard, settings: SettingsKeeper
    ) -> None:
        self._s = services
        self._reader = reader
        self._guard = guard
        self._settings = settings
        self._lock = threading.Lock()
        self._summarizing: set[str] = set()

    @property
    def model(self) -> SummaryModel:
        return self._settings.current.summary_model

    def set_model(self, model: SummaryModel) -> None:
        """Choose Claude Code's model."""
        self._settings.update(summary_model=model)

    @property
    def choice(self) -> SummaryChoice:
        settings = self._settings.current
        tool = settings.summary_tool
        if tool == "claude":
            return SummaryChoice(tool, settings.summary_model)
        if tool == "custom":
            return SummaryChoice(tool, command=settings.summary_command)
        return SummaryChoice(tool, settings.summary_tool_models.get(tool, ""))

    def set_tool(self, tool: SummaryTool) -> None:
        self._settings.update(summary_tool=tool)

    def set_tool_model(self, model: str) -> None:
        """Choose the model of the chosen tool other than Claude Code; "" for its own default."""
        model = model.strip()
        problem = model_problem(model)
        if problem is not None:
            raise ValueError(problem)
        self._settings.edit(lambda now: {"summary_tool_models": _with_model(now, model)})

    def set_command(self, line: str) -> None:
        """Keep the user's own command line that summarizes."""
        line = line.strip()
        if any(ord(char) < _SPACE for char in line):
            msg = "The command may not hold control characters: write it on one line."
            raise ValueError(msg)
        try:
            split_command(line)
        except ValueError as error:
            msg = f"The command cannot be read ({error}): close every quote."
            raise ValueError(msg) from None
        self._settings.update(summary_command=line)

    def summarize(self, run_id: str) -> RunNotes:
        """Have the chosen program summarize; the summary names an entry that has no title yet.

        Blocks for seconds to minutes; the UI calls it off its event loop.
        """
        with self._guard.work():
            transcript = self._reader.transcript(run_id)
            if transcript is None:
                msg = "Transcribe the recording first; the summary is written from the transcript."
                raise InvalidTransitionError(msg)
            choice = self.choice
            if choice.tool == "custom" and not choice.command:
                msg = "Enter the command that summarizes in the settings first."
                raise InvalidTransitionError(msg)
            self._reader.notes(run_id)  # a notes file that cannot be read would lose the summary
            with self._slot(run_id):
                written = self._s.summarizer.summarize(
                    format_transcript(transcript),
                    choice,
                    language=LANGUAGES.get(transcript.language, transcript.language),
                )
                # Read now: the title may have changed meanwhile.
                notes = self._reader.notes(run_id)
                credit = choice.credit()
                summary = Summary(markdown=written.markdown, model=credit, created=self._s.now())
                title = notes.title or _fit(clean_title(written.title)) or None
                updated = notes.model_copy(update={"summary": summary, "title": title})
                self._s.store.save_notes(run_id, updated)
        self._guard.changed()
        return updated

    @contextmanager
    def _slot(self, run_id: str) -> Iterator[None]:
        """Let one summary of a run be in flight, however many windows ask for it."""
        with self._lock:
            if run_id in self._summarizing:
                msg = "This recording is already being summarized; wait for it to finish."
                raise InvalidTransitionError(msg)
            self._summarizing.add(run_id)
        try:
            yield
        finally:
            with self._lock:
                self._summarizing.discard(run_id)
