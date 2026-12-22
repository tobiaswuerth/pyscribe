from functools import partial

from nicegui import ui

from pyscribe.domain.transcription import LANGUAGES
from pyscribe.ui.control.stages import StageState
from pyscribe.ui.control.transcription import models_by_language
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.commands import Copying, NoteSaving, RunCommands
from pyscribe.ui.view.describe import shown_title, summarizer_name
from pyscribe.ui.view.elements import (
    Look,
    folder_items,
    menu,
    menu_entry,
    menu_label,
    text_button,
)
from pyscribe.ui.view.window import Window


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
        elif state == "done" and not view.has_audio:
            copy = partial(self._copying.transcript, run_id)
            text_button("Copy transcript", copy).mark(f"copy:{run_id}")
        elif state == "done":
            with menu(self._menu_button("Transcript", f"transcript-menu:{run_id}")) as outer:
                copy_item = menu_entry(
                    "Copy transcript", partial(self._copying.transcript, run_id), f"copy:{run_id}"
                )
                copy_item.on("mouseenter", self._again(run_id, outer).close)
        elif view.has_audio and view.recording is None:
            with ui.element("div").classes("ps-split"):
                text_button(
                    "Transcribe", partial(self._commands.transcribe, run_id), look="filled"
                ).mark(f"transcribe:{run_id}")
                other = self._menu_button("", f"transcribe-menu:{run_id}", look="filled")
                other.props('aria-label="Transcribe with another model"')
                with menu(other) as models:
                    self._models(models, run_id)

    def _again(self, run_id: str, outer: ui.menu) -> ui.menu:
        again = ui.menu_item("Transcribe again", auto_close=False)
        with again.mark(f"transcribe-again:{run_id}"), ui.item_section().props("side"):
            ui.icon("chevron_right")
        models = menu(again).props('anchor="top end" self="top start"')
        with models.mark(f"transcribe-models:{run_id}"):
            self._models(outer, run_id)
        again.on("mouseenter", models.open)
        return models

    def _models(self, outer: ui.menu, run_id: str) -> None:
        options = self._w.c.settings.transcription.options
        for language, models in models_by_language(options.language):
            menu_label(LANGUAGES[language])
            for model in models:
                default = (language, model.id) == (options.language, options.model)
                menu_entry(
                    model.name,
                    partial(self._transcribe_with, outer, run_id, model.id, language),
                    f"transcribe-with:{run_id}:{language}:{model.id}",
                    "default" if default else "",
                )

    async def _transcribe_with(
        self, outer: ui.menu, run_id: str, model: str, language: str
    ) -> None:
        outer.close()  # the submenu closes itself
        await self._commands.transcribe(run_id, model, language)

    def summary(self, view: RunView, state: StageState) -> None:
        run_id = view.id
        if state == "done":
            with menu(self._menu_button("Summary", f"summary-menu:{run_id}")):
                summary = view.notes.summary
                text = summary.markdown if summary is not None else ""
                menu_entry(
                    "Copy summary",
                    partial(self._copying.copy, text, "Summary"),
                    f"copy-summary:{run_id}",
                )
                menu_entry(
                    "Summarize again",
                    partial(self._commands.summarize, run_id, again=True),
                    f"summarize:{run_id}",
                )
        elif state in {"next", "ready", "running"}:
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
        with menu(self._menu_button("Export", f"export:{run_id}", look=look)):
            menu_entry(
                "Copy note as Markdown",
                partial(self._copying.markdown, run_id),
                f"copy-md:{run_id}",
            )
            menu_entry(
                "Copy note as text", partial(self._copying.text, run_id), f"copy-text:{run_id}"
            )
            ui.separator()
            menu_label("Save note as Markdown in")
            self._folders(run_id)
            ui.separator()
            menu_entry(
                "Save note as text…",
                partial(self._notes.save_text, run_id),
                f"save-text:{run_id}",
            )
            if view.has_audio and view.recording is None:
                ui.separator()
                menu_entry(
                    "Save audio…", partial(self._notes.save_audio, run_id), f"save-audio:{run_id}"
                )

    def _folders(self, run_id: str) -> None:
        folder_items(
            self._w.c.notes.folders,
            partial(self._notes.save, run_id),
            partial(self._notes.save_elsewhere, run_id),
            marker=f"save-md:{run_id}",
            other_marker=f"notes-dir:{run_id}",
        )

    def delete_audio(self, view: RunView, _state: StageState) -> None:
        run_id, title = view.id, shown_title(view, year=self._w.c.now().year)
        c = self._w.c
        text_button(
            "Delete",
            lambda: self._w.confirm.ask(
                "Delete the audio?",
                f"The audio of \u201c{title}\u201d goes; its transcript stays, but it cannot "
                "be transcribed again. This cannot be undone.",
                lambda: c.actions.delete_audio(run_id),
            ),
            look="remove",
        ).mark(f"delete-audio:{run_id}")

    @staticmethod
    def _menu_button(text: str, marker: str, *, look: Look = "quiet") -> ui.button:
        return text_button(text, look=look).props("icon-right=expand_more").mark(marker)
