from collections.abc import Awaitable, Callable
from pathlib import Path

from nicegui import run, ui

from pyscribe.domain.notes import NoteFormat
from pyscribe.ui.control.notes import NoteExistsError
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.window import Window


class RunCommands:
    def __init__(
        self, w: Window, redraw: Callable[[], None], reload: Callable[[], Awaitable[None]]
    ) -> None:
        self._w = w
        self._redraw = redraw
        self._reload = reload

    async def transcribe(
        self, run_id: str, model: str | None = None, language: str | None = None
    ) -> None:
        self._w.feedback.guard(lambda: self._w.c.actions.transcribe(run_id, model, language))
        await self._reload()

    def abort(self, run_id: str) -> None:
        self._w.feedback.guard(lambda: self._w.c.actions.abort(run_id))

    async def summarize(self, run_id: str, *, again: bool = False) -> None:
        summarizing = self._w.state.summarizing
        shown = run_id in summarizing  # a refused second press must not hide the first
        summarizing.add(run_id)
        self._redraw()
        try:
            # Claude takes seconds to minutes; the window stays usable meanwhile.
            summaries = self._w.c.summaries
            notes = await run.io_bound(
                summaries.summarize if again else summaries.summarize_missing, run_id
            )
        except USER_ERRORS as error:
            self._w.feedback.fail(error, persistent=True)
        else:
            name = f" of \u201c{notes.title}\u201d" if notes.title else ""
            self._w.feedback.notify(f"Summary{name} ready.", kind="positive")
        finally:
            if not shown:
                summarizing.discard(run_id)
        self._redraw()  # the button stops loading even when the summary failed
        await self._reload()


class Copying:
    def __init__(self, w: Window) -> None:
        self._w = w

    async def transcript(self, run_id: str) -> None:
        text = self._w.feedback.guard(lambda: self._w.c.runs.transcript_text(run_id))
        if text is not None:
            await self.copy(text, "Transcript")

    async def markdown(self, run_id: str) -> None:
        note = self._w.feedback.guard(lambda: self._w.c.notes.markdown(run_id))
        if note is not None:
            await self.copy(note, "Markdown note")

    async def text(self, run_id: str) -> None:
        note = self._w.feedback.guard(lambda: self._w.c.notes.text(run_id))
        if note is not None:
            await self.copy(note, "Note")

    async def copy(self, text: str, what: str) -> None:
        if await self._w.clipboard.copy(text):
            self._w.feedback.notify(f"{what} copied to the clipboard.", kind="positive")
        else:
            self._w.feedback.notify(
                f"{what} could not be copied: the window refused to use the clipboard. "
                "Select the text and copy it by hand.",
                kind="negative",
                timeout=8000,
            )


class NoteSaving:
    def __init__(self, w: Window, chosen: Callable[[], None]) -> None:
        self._w = w
        self._chosen = chosen

    def save(self, run_id: str, folder: Path) -> None:
        self._write(run_id, folder, "markdown")

    async def save_text(self, run_id: str) -> None:
        folder = await self._pick("Folder for the note")
        if folder is not None:
            self._write(run_id, folder, "text")

    async def _pick(self, title: str) -> Path | None:
        c = self._w.c
        return await self._w.dialogs.pick_folder(c.notes.folder or c.folder.path, title)

    def _write(self, run_id: str, folder: Path | None, note_format: NoteFormat) -> None:
        notes = self._w.c.notes
        try:
            path = notes.save(run_id, folder=folder, note_format=note_format)
        except NoteExistsError as error:
            self._w.confirm.ask(
                "Replace the note?",
                f"{error} What was added to it is lost.",
                lambda: notes.save(run_id, replace=True, folder=folder, note_format=note_format),
                label="Replace",
                then=self.saved,
            )
            return
        except USER_ERRORS as error:
            self._w.feedback.fail(error)
            return
        self.saved(path)

    async def save_audio(self, run_id: str) -> None:
        folder = await self._pick("Folder for the audio")
        if folder is None:
            return
        export = self._w.c.audio_export
        with self._w.feedback.client:
            saving = ui.notification("Saving the audio\u2026", spinner=True, timeout=None)
        saving.mark("saving-audio")
        try:
            path = await self._w.background.offload(lambda: export.save(run_id, folder))
        finally:
            saving.dismiss()
        if path is not None:
            self._w.feedback.notify(f"Saved {path.name} in {path.parent}.", kind="positive")

    async def pick_notes_folder(self) -> Path | None:
        return await self._pick("Folder for notes")

    async def save_elsewhere(self, run_id: str) -> None:
        folder = await self.pick_notes_folder()
        if folder is not None:
            self._write(run_id, folder, "markdown")  # listed once the note is in it

    def saved(self, path: Path) -> None:
        self._w.feedback.notify(f"Saved {path.name} in {path.parent}.", kind="positive")
        self._chosen()  # the step says where; a Markdown note's folder comes first in the menus

    async def choose_folder(self) -> bool:
        c = self._w.c
        folder = await self.pick_notes_folder()
        if folder is None or not self._w.feedback.ok(lambda: c.notes.set_folder(folder)):
            return False
        self._chosen()  # the settings and the menus name the folder
        return True
