"""The buttons of the recording shown, each wired to its command."""

from nicegui import ui

from pyscribe.domain.jobs import JobState
from pyscribe.ui.control.transcription import presets_for
from pyscribe.ui.control.views import RunDetails, RunView
from pyscribe.ui.view.bulk import BulkCommands
from pyscribe.ui.view.commands import Copying, NoteSaving, RunCommands
from pyscribe.ui.view.describe import folder_labels, summarizer_name
from pyscribe.ui.view.window import Window


class RunButtons:
    """Transcribe, Summarize, Copy, Archive and Delete for the recording shown, as it allows."""

    def __init__(
        self,
        w: Window,
        commands: RunCommands,
        copying: Copying,
        notes: NoteSaving,
        bulk: BulkCommands,
    ) -> None:
        """`bulk` archives: one recording is archived as several are."""
        self._w = w
        self._commands = commands
        self._copying = copying
        self._notes = notes
        self._bulk = bulk

    def row(self, view: RunView, details: RunDetails | None) -> None:
        state = view.status.state if view.status else None
        transcribed = details is not None and details.transcript is not None
        with ui.row().classes("w-full items-center gap-2 py-1"):
            if state in {JobState.QUEUED, JobState.RUNNING}:
                ui.button(
                    "Abort",
                    icon="close",
                    color=None,
                    on_click=lambda r=view.id: self._commands.abort(r),
                ).props("outline no-caps").classes("ps-error").mark(f"abort:{view.id}")
            elif view.recording is None:
                if view.info is not None:
                    self.run_actions(view, transcribed=transcribed, state=state)
                ui.space()
                self.archive_button(view)
                self.delete_buttons(view, transcribed=transcribed)

    def run_actions(self, view: RunView, *, transcribed: bool, state: JobState | None) -> None:
        if view.info is not None and not view.info.audio_deleted:
            self.transcribe_button(view.id, again=state is JobState.DONE)
        if transcribed:
            ui.button(
                "Summarize again" if view.notes.summary else "Summarize",
                icon="auto_awesome",
                on_click=lambda r=view.id: self._commands.summarize(r),
            ).props(
                "unelevated no-caps color=deep-purple"
                + (" loading" if view.id in self._w.state.summarizing else "")
            ).mark(f"summarize:{view.id}").tooltip(
                f"Write a summary and a title with {summarizer_name(self._w.c.summaries.choice)}"
            )
            ui.button(
                "Copy text",
                icon="content_copy",
                on_click=lambda r=view.id: self._copying.transcript(r),
            ).props("outline no-caps").mark(f"copy:{view.id}")
        if transcribed or view.notes.summary is not None:
            self.markdown_button(view.id)

    def markdown_button(self, run_id: str) -> None:
        """Copy the note, or from the arrow save it as a file in one of the notes folders."""
        folders = self._w.c.notes.folders
        with (
            ui.dropdown_button(
                "Copy Markdown",
                icon="description",
                split=True,
                on_click=lambda: self._copying.markdown(run_id),
            )
            .props("outline no-caps")
            .mark(f"copy-md:{run_id}")
            .tooltip("Title, summary and transcript as a Markdown note, e.g. for Obsidian")
        ):
            if not folders:
                ui.item("Save as a file...", on_click=lambda: self._notes.save(run_id)).mark(
                    f"save-md:{run_id}"
                )
                return
            for number, (folder, label) in enumerate(
                zip(folders, folder_labels(folders), strict=True)
            ):
                ui.item(
                    f"Save in {label}", on_click=lambda f=folder: self._notes.save(run_id, f)
                ).mark(
                    f"save-md:{run_id}" if number == 0 else f"save-md:{run_id}:{number}"
                ).tooltip(str(folder))
            ui.item("Other folder...", on_click=lambda: self._notes.save_elsewhere(run_id)).mark(
                f"notes-dir:{run_id}"
            )

    def archive_button(self, view: RunView) -> None:
        archived = view.archived
        ui.button(
            "Unarchive" if archived else "Archive",
            icon="unarchive" if archived else "archive",
            color=None,
            on_click=lambda: self._bulk.archive([view.id], archived=not archived),
        ).props("outline no-caps").classes("ps-muted").mark(f"archive:{view.id}").tooltip(
            "Back into the list"
            if archived
            else "Out of the list; 'Show archived' at the end of the list shows it again"
        )

    def delete_buttons(self, view: RunView, *, transcribed: bool) -> None:
        run_id, title = view.id, view.title
        c, confirm = self._w.c, self._w.confirm
        if view.info is not None and transcribed and not view.info.audio_deleted:
            ui.button(
                "Delete audio",
                icon="music_off",
                color=None,
                on_click=lambda: confirm.ask(
                    f"Delete the audio files of '{title}'? The transcript stays, but the "
                    "recording cannot be transcribed again. This cannot be undone.",
                    lambda: c.actions.delete_audio(run_id),
                ),
            ).props("outline no-caps").classes("ps-muted").mark(f"delete-audio:{run_id}")
        ui.button(
            "Delete",
            icon="delete",
            color=None,
            on_click=lambda: confirm.ask(
                f"Delete the recording '{title}' with its audio and transcript? "
                "This cannot be undone.",
                lambda: c.actions.delete_run(run_id),
            ),
        ).props("outline no-caps").classes("ps-error").mark(f"delete:{run_id}")

    def transcribe_button(self, run_id: str, *, again: bool) -> None:
        """Transcribe with the model from the settings, or pick another one from the arrow."""
        with (
            ui.dropdown_button(
                "Transcribe again" if again else "Transcribe",
                icon="subtitles",
                split=True,
                on_click=lambda: self._commands.transcribe(run_id),
            )
            .props("outline no-caps" if again else "unelevated no-caps")
            .mark(f"transcribe:{run_id}")
        ):
            language = self._w.c.settings.transcription.options.language
            for model in presets_for(language):
                ui.item(
                    f"With {model.label}",
                    on_click=lambda m=model.id: self._commands.transcribe(run_id, m),
                ).mark(f"transcribe-with:{run_id}:{model.id}")
