from collections.abc import Callable
from functools import partial

from nicegui import ui

from pyscribe.ui.control.stages import StageState
from pyscribe.ui.control.transcription import presets_for
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.commands import Copying, NoteSaving, RunCommands
from pyscribe.ui.view.describe import folder_labels, summarizer_name
from pyscribe.ui.view.elements import Look, menu, menu_label, text_button
from pyscribe.ui.view.window import Window


def _item(text: str, action: Callable[[], object], marker: str, side: str = "") -> ui.menu_item:
    with (
        ui.menu_item(on_click=action).mark(marker) as item,
        ui.row().classes("items-center w-full no-wrap gap-4"),
    ):
        ui.label(text)
        if side:
            ui.space()
            ui.label(side).classes("text-xs ps-muted pl-4")
    return item


class StepActions:
    def __init__(
        self, w: Window, commands: RunCommands, copying: Copying, notes: NoteSaving
    ) -> None:
        self._w = w
        self._commands = commands
        self._copying = copying
        self._notes = notes

    def transcript(self, view: RunView, state: StageState) -> None:
        run_id = view.id
        if state == "running":
            text_button("Abort", partial(self._commands.abort, run_id), look="busy").mark(
                f"abort:{run_id}"
            )
        elif state == "done":
            with self._menu_button("Transcript", f"transcript-menu:{run_id}"), menu() as outer:
                _item(
                    "Copy transcript", partial(self._copying.transcript, run_id), f"copy:{run_id}"
                )
                if view.has_audio:
                    self._again(run_id, outer)
        elif view.has_audio and view.recording is None:
            text_button(
                "Transcribe", partial(self._commands.transcribe, run_id), look="filled"
            ).mark(f"transcribe:{run_id}")

    def _again(self, run_id: str, outer: ui.menu) -> None:
        with ui.menu_item("Transcribe again", auto_close=False).mark(f"transcribe-again:{run_id}"):
            with ui.item_section().props("side"):
                ui.icon("chevron_right")
            with menu().props('anchor="top end" self="top start"'):
                options = self._w.c.settings.transcription.options
                for model in presets_for(options.language):
                    _item(
                        model.label.split(" - ", 1)[-1],
                        partial(self._transcribe_with, outer, run_id, model.id),
                        f"transcribe-with:{run_id}:{model.id}",
                        "default" if model.id == options.model else "",
                    )

    async def _transcribe_with(self, outer: ui.menu, run_id: str, model: str) -> None:
        outer.close()  # the submenu closes itself
        await self._commands.transcribe(run_id, model)

    def summary(self, view: RunView, state: StageState) -> None:
        run_id = view.id
        if state == "done":
            with self._menu_button("Summary", f"summary-menu:{run_id}"), menu():
                summary = view.notes.summary
                text = summary.markdown if summary is not None else ""
                _item(
                    "Copy summary",
                    partial(self._copying.copy, text, "Summary"),
                    f"copy-summary:{run_id}",
                )
                _item(
                    "Summarize again",
                    partial(self._commands.summarize, run_id),
                    f"summarize:{run_id}",
                )
        elif state in {"next", "running"}:
            look: Look = "busy" if state == "running" else "filled"
            button = text_button(
                "Summarizing" if state == "running" else "Summarize",
                partial(self._commands.summarize, run_id),
                look=look,
            ).mark(f"summarize:{run_id}")
            writer = summarizer_name(self._w.c.summaries.choice)
            button.tooltip(f"Write a summary and a title with {writer}")
            if state == "running":
                button.props("loading")

    def export(self, view: RunView, state: StageState) -> None:
        run_id = view.id
        look: Look = "filled" if state == "next" else "quiet"
        with self._menu_button("Export", f"export:{run_id}", look=look), menu():
            _item(
                "Copy note as Markdown",
                partial(self._copying.markdown, run_id),
                f"copy-md:{run_id}",
            )
            _item("Copy note as text", partial(self._copying.text, run_id), f"copy-text:{run_id}")
            ui.separator()
            menu_label("Save note as Markdown in")
            self._folders(run_id)
            ui.separator()
            _item(
                "Save note as text…",
                partial(self._notes.save_text, run_id),
                f"save-text:{run_id}",
            )

    def _folders(self, run_id: str) -> None:
        folders = self._w.c.notes.folders
        for number, (folder, label) in enumerate(zip(folders, folder_labels(folders), strict=True)):
            marker = f"save-md:{run_id}" if number == 0 else f"save-md:{run_id}:{number}"
            item = _item(
                label,
                partial(self._notes.save, run_id, folder),
                marker,
                "last used" if number == 0 else "",
            )
            item.tooltip(str(folder))
        _item(
            "Other folder…" if folders else "Choose a folder…",
            partial(self._notes.save_elsewhere, run_id),
            f"notes-dir:{run_id}",
        )

    def delete_audio(self, view: RunView, _state: StageState) -> None:
        run_id, title = view.id, view.title
        c = self._w.c
        text_button(
            "Delete now",
            lambda: self._w.confirm.ask(
                f"Delete the audio files of '{title}'? The transcript stays, but the "
                "recording cannot be transcribed again. This cannot be undone.",
                lambda: c.actions.delete_audio(run_id),
            ),
            look="danger",
        ).mark(f"delete-audio:{run_id}")

    @staticmethod
    def _menu_button(text: str, marker: str, *, look: Look = "quiet") -> ui.button:
        button = text_button(text, look=look).props("icon-right=expand_more").mark(marker)
        button.props('aria-haspopup="menu"')
        return button
