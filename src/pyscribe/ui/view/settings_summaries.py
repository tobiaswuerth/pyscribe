"""The settings of summaries and notes: what writes the summaries, and the notes folders."""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from nicegui import ui
from nicegui.events import GenericEventArguments

from pyscribe.domain.notes import SUMMARY_MODELS
from pyscribe.domain.summaries import SUMMARY_TOOLS, SummaryTool
from pyscribe.ui.view.window import Window

TOOL_NOTES: dict[SummaryTool, str] = {
    "claude": (
        "Runs your Claude Code login (the 'claude' command) with every tool off; the transcript "
        "is sent to Claude."
    ),
    "codex": (
        "Runs 'codex exec' in its read-only sandbox, with its shell, web search, plugins and "
        "every other tool off that Codex 0.162 lists; the transcript is sent to the model Codex "
        "uses. A later Codex may add tools PyScribe does not know to switch off."
    ),
    "pi": (
        "Runs 'pi --print' with every tool, extension, skill and context file off; the transcript "
        "is sent to the model Pi uses."
    ),
    "openclaw": (
        "Runs 'openclaw agent exec' with every tool denied and no skills or workspace files; the "
        "transcript is sent to the model OpenClaw uses."
    ),
    "custom": (
        "Your command gets the instructions and the transcript on standard input and answers "
        "with the notes in Markdown, the title first as a '# ' heading (or as JSON with title "
        "and summary_markdown). It runs as you wrote it: make sure it cannot use tools on the "
        "transcript, which may tell it to."
    ),
}


class Change(Protocol):
    def __call__(
        self, action: Callable[[], None], *, rerender: bool = False, typed: bool = False
    ) -> None: ...


class SummarySettings:
    """The program that writes summaries, with its model or the user's command line."""

    def __init__(self, w: Window, change: Change) -> None:
        """`change` applies a change as the settings dialog does."""
        self._w = w
        self._change = change

    def render(self) -> None:
        summaries = self._w.c.summaries
        choice = summaries.choice
        ui.label("Summaries").classes("ps-section pt-2")
        with ui.row().classes("w-full gap-4 items-end no-wrap"):
            ui.select(
                dict(SUMMARY_TOOLS),
                value=choice.tool,
                label="Summarize with",
                on_change=lambda e: self._change(
                    lambda: summaries.set_tool(e.value), rerender=True
                ),
            ).classes("w-48").mark("summary-tool")
            if choice.tool == "claude":
                ui.select(
                    dict(SUMMARY_MODELS),
                    value=choice.model,
                    label="Claude model",
                    on_change=lambda e: self._change(lambda: summaries.set_model(e.value)),
                ).classes("flex-1").mark("summary-model")
            elif choice.tool == "custom":
                command = ui.input("Command", value=choice.command).mark("summary-command")
                self._kept(command, summaries.set_command)
            else:
                model = ui.input("Model", value=choice.model, placeholder="the tool's own default")
                self._kept(model.mark("summary-tool-model"), summaries.set_tool_model)
        ui.label(TOOL_NOTES[choice.tool]).classes("text-xs ps-muted").mark("summary-tool-note")

    def _kept(self, field: ui.input, keep: Callable[[str], None]) -> None:
        """Keep what is typed in a field on Enter and when the field loses the focus.

        What is refused stays in the field for correcting.
        """
        field.props("dense").classes("flex-1")

        def kept(_event: GenericEventArguments) -> None:
            self._change(lambda: keep(str(field.value or "")), rerender=True, typed=True)

        field.on("keydown.enter", kept)
        field.on("blur", kept)


class NotesFolders:
    """The folders notes are saved in, the latest first; one can be added or taken off."""

    def __init__(self, w: Window, change: Change, add: Callable[[], object]) -> None:
        """`add` asks for a folder and puts it first."""
        self._w = w
        self._change = change
        self._add = add

    def render(self) -> None:
        notes = self._w.c.notes
        ui.label("Notes folders").classes("ps-section pt-2")
        if not notes.folders:
            ui.label("No folder yet").classes("text-sm ps-muted")
        for number, folder in enumerate(notes.folders):
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                ui.label(str(folder)).classes("text-sm ellipsis min-w-0 flex-1").mark(
                    f"notes-dir-shown:{number}"
                )
                ui.button(icon="close", on_click=lambda f=folder: self._forget(f)).props(
                    'outline round dense size=sm aria-label="Take this folder off the list"'
                ).mark(f"forget-notes-dir:{number}")
        ui.button("Add folder", icon="create_new_folder", on_click=self._add).props(
            "outline dense no-caps"
        ).mark("notes-dir")
        ui.label(
            "The arrow beside Copy Markdown saves a recording's note in one of these folders as "
            "'YYYYMMDD - title.md', for example into an Obsidian vault; the folder last saved in "
            "comes first. Taking a folder off the list leaves its notes where they are."
        ).classes("text-xs ps-muted")

    def _forget(self, folder: Path) -> None:
        self._change(lambda: self._w.c.notes.forget_folder(folder), rerender=True)
