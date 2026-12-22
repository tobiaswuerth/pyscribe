import re
from collections.abc import Callable

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import TITLE_MAX, RunNotes, Summary, clean_title
from pyscribe.domain.summaries import (
    CLAUDE_DEFAULT_MODEL,
    DEFAULT_MODELS,
    SummaryChoice,
    SummaryTool,
    model_problem,
)
from pyscribe.domain.transcript import format_transcript
from pyscribe.domain.transcription import LANGUAGES
from pyscribe.storage.settings import Settings
from pyscribe.summary.command_line import split_command
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import AlreadySummarizingError, SettingsKeeper, WorkGuard

_SPACE = 0x20
WORD_SLACK = 40
"""The longest end of a title that is dropped to avoid cutting a word in two."""


def _fit(title: str) -> str:
    if len(title) <= TITLE_MAX:
        return title
    head, space, partial = title[: TITLE_MAX + 1].rpartition(" ")
    return (head if space and len(partial) <= WORD_SLACK else title[:TITLE_MAX]).strip()


def _with_model(settings: Settings, model: str) -> dict[str, str]:
    models = dict(settings.summary_tool_models)
    models.pop(settings.summary_tool, None)
    return models | ({settings.summary_tool: model} if model else {})


def _model_update(settings: Settings, model: str) -> dict[str, object]:
    if settings.summary_tool == "claude":
        return {"summary_model": model or CLAUDE_DEFAULT_MODEL}
    return {"summary_tool_models": _with_model(settings, model)}


_LANGUAGE_CODE = re.compile(r"[a-z]{2,3}")


def _always() -> bool:
    return True


class Summaries:
    def __init__(
        self, services: Services, reader: RunReader, guard: WorkGuard, settings: SettingsKeeper
    ) -> None:
        self._s = services
        self._reader = reader
        self._guard = guard
        self._settings = settings
        self._told: list[Callable[[str], None]] = []

    def when_written(self, listener: Callable[[str], None]) -> None:
        self._told.append(listener)

    @property
    def choice(self) -> SummaryChoice:
        settings = self._settings.current
        tool = settings.summary_tool
        if tool == "claude":
            return SummaryChoice(tool, settings.summary_model or CLAUDE_DEFAULT_MODEL)
        if tool == "custom":
            return SummaryChoice(tool, command=settings.summary_command)
        chosen = settings.summary_tool_models.get(tool) or DEFAULT_MODELS.get(tool, "")
        return SummaryChoice(tool, chosen)

    def set_tool(self, tool: SummaryTool) -> None:
        self._settings.update(summary_tool=tool)

    def set_tool_model(self, model: str) -> None:
        model = model.strip()
        problem = model_problem(model)
        if problem is not None:
            raise ValueError(problem)
        self._settings.edit(lambda now: _model_update(now, model))

    def set_command(self, line: str) -> None:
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

    def summarize_missing(self, run_id: str) -> RunNotes:
        return self.summarize(run_id, lambda: self._reader.notes(run_id).summary is None)

    def summarize(self, run_id: str, wanted: Callable[[], bool] = _always) -> RunNotes:
        # Blocks for seconds to minutes; the UI calls it off its event loop.
        with self._guard.work(), self._guard.hold(run_id, "summary"):
            if not wanted():
                msg = "This recording was summarized meanwhile."
                raise AlreadySummarizingError(msg)
            # Read once no transcription can change it.
            transcript = self._reader.transcript(run_id)
            if transcript is None:
                msg = "Transcribe the recording first; the summary is written from the transcript."
                raise InvalidTransitionError(msg)
            choice = self.choice
            if choice.tool == "custom" and not choice.command:
                msg = "Enter the command that summarizes in the settings first."
                raise InvalidTransitionError(msg)
            # A notes file that cannot be read would lose the summary.
            notes = self._reader.notes(run_id)
            written = self._s.summarizer.summarize(
                format_transcript(transcript),
                choice,
                language=_language_name(transcript.language),
                context=notes.user_notes,
            )
            summary = Summary(
                markdown=written.markdown, model=choice.credit(), created=self._s.now()
            )
            fitted = _fit(clean_title(written.title)) or None
            # The title given meanwhile is kept.
            updated = self._reader.change_notes(
                run_id,
                lambda notes: notes.model_copy(
                    update={"summary": summary, "title": notes.title or fitted}
                ),
            )
            for listener in self._told:
                listener(run_id)
        self._guard.changed()
        return updated


def _language_name(code: str) -> str:
    # The code comes from a file anyone can edit, and goes into the instruction, not the data.
    if code in LANGUAGES:
        return LANGUAGES[code]
    return code if _LANGUAGE_CODE.fullmatch(code) else ""
