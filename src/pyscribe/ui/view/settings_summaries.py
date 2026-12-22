from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Protocol

from nicegui import ui
from nicegui.events import GenericEventArguments

from pyscribe.domain.summaries import DEFAULT_MODELS, SUMMARY_TOOLS, SummaryTool
from pyscribe.ui.view.elements import icon_button, text_button
from pyscribe.ui.view.settings_layout import setting
from pyscribe.ui.view.window import Window

TOOL_NOTES: dict[SummaryTool, str] = {
    "claude": (
        "Runs your Claude Code login (the 'claude' command) with every tool off; the transcript "
        "and your notes are sent to Claude."
    ),
    "codex": (
        "Runs 'codex exec' in its read-only sandbox, with its shell, web search, plugins and "
        "every other tool off that Codex 0.162 lists; the transcript and your notes are sent to "
        "the model Codex uses. A later Codex may add tools PyScribe does not know to switch off."
    ),
    "pi": (
        "Runs 'pi --print' with every tool, extension, skill and context file off; the transcript "
        "and your notes are sent to the model Pi uses."
    ),
    "openclaw": (
        "Runs 'openclaw agent exec' with every tool denied and no skills or workspace files; the "
        "transcript and your notes are sent to the model OpenClaw uses."
    ),
    "custom": (
        "Your command gets the instructions, the transcript and your notes as UTF-8 on standard "
        "input and answers in UTF-8 with the notes in Markdown, the title first as a '# ' heading "
        "(or as JSON with title and summary_markdown). It runs as you wrote it: make sure it "
        "cannot use tools on the transcript, which may tell it to."
    ),
}


class Change(Protocol):
    def __call__(
        self, action: Callable[[], None], *, rerender: bool = False, typed: bool = False
    ) -> None: ...


class SummarySettings:
    def __init__(self, w: Window, change: Change) -> None:
        self._w = w
        self._change = change

    def render(self) -> None:
        summaries = self._w.c.summaries
        choice = summaries.choice
        automatic = self._w.c.automatic
        with setting("Summarize automatically", sub="When the transcript is ready"):
            ui.switch(
                value=automatic.summaries,
                on_change=lambda e: self._change(lambda: automatic.set_summaries(enabled=e.value)),
            ).props('dense aria-label="Summarize automatically"').mark("auto-summarize")
        with setting("Summarize with", tip=TOOL_NOTES[choice.tool]):
            ui.select(
                dict(SUMMARY_TOOLS),
                value=choice.tool,
                on_change=lambda e: self._change(
                    lambda: summaries.set_tool(e.value), rerender=True
                ),
            ).props('dense outlined aria-label="Summarize with"').classes("ps-field w-48").mark(
                "summary-tool"
            )
        if choice.tool == "custom":
            with setting("Command"):
                command = ui.input(value=choice.command).props('aria-label="Command"')
                command.mark("summary-command")
                self._kept(command, summaries.set_command)
        else:
            with setting("Model", tip="The model's id, as the tool names it."):
                default = DEFAULT_MODELS.get(choice.tool) or "the tool's own default"
                model = ui.input(value=choice.model, placeholder=default)
                model.props('aria-label="Model"')
                self._kept(model.mark("summary-tool-model"), summaries.set_tool_model)

    def _kept(self, field: ui.input, keep: Callable[[str], None]) -> None:
        # What is refused stays in the field for correcting.
        field.props("dense outlined").classes("ps-field w-48")

        last = str(field.value or "")

        def kept(_event: GenericEventArguments) -> None:
            nonlocal last
            text = str(field.value or "")
            if text != last:
                last = text
                self._change(lambda: keep(text), rerender=True, typed=True)

        field.on("keydown.enter", kept)
        field.on("blur", kept)


class NotesFolders:
    def __init__(self, w: Window, change: Change, add: Callable[[], object]) -> None:
        self._w = w
        self._change = change
        self._add = add

    def render(self) -> None:
        notes = self._w.c.notes
        for number, folder in enumerate(notes.folders):
            with ui.element("div").classes("ps-setting w-full"):
                ui.icon("folder").classes("ps-muted")
                ui.label(str(folder)).classes("ps-path min-w-0 flex-1").mark(
                    f"notes-dir-shown:{number}"
                )
                icon_button(
                    "close", "Take this folder off the list", partial(self._forget, folder)
                ).mark(f"forget-notes-dir:{number}")
        with setting("Notes folders", sub="Offered in Export, the latest first"):
            text_button("Add folder\u2026", self._add).mark("notes-dir")

    def _forget(self, folder: Path) -> None:
        self._change(lambda: self._w.c.notes.forget_folder(folder), rerender=True)
