"""What the buttons of a recording do: transcribe, abort, summarize, copy and save notes."""

from collections.abc import Awaitable, Callable
from pathlib import Path

from nicegui import run

from pyscribe.ui.control.notes import NoteExistsError
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.window import Window


class RunCommands:
    """Starts and stops the work on one recording, and redraws what it changes."""

    def __init__(
        self, w: Window, redraw: Callable[[], None], reload: Callable[[], Awaitable[None]]
    ) -> None:
        """`redraw` draws the middle again; `reload` reads the folder and redraws it all."""
        self._w = w
        self._redraw = redraw
        self._reload = reload

    async def transcribe(self, run_id: str, model: str | None = None) -> None:
        self._w.feedback.guard(lambda: self._w.c.actions.transcribe(run_id, model))
        await self._reload()

    def abort(self, run_id: str) -> None:
        self._w.feedback.guard(lambda: self._w.c.actions.abort(run_id))

    async def summarize(self, run_id: str) -> None:
        summarizing = self._w.state.summarizing
        shown = run_id in summarizing  # a refused second press must not hide the first
        summarizing.add(run_id)
        self._redraw()
        try:
            # Claude takes seconds to minutes; the window stays usable meanwhile.
            notes = await run.io_bound(self._w.c.summaries.summarize, run_id)
        except USER_ERRORS as error:
            self._w.feedback.fail(error, persistent=True)
        else:
            name = f" of '{notes.title}'" if notes.title else ""
            self._w.feedback.notify(f"Summary{name} ready.", kind="positive")
        finally:
            if not shown:
                summarizing.discard(run_id)
        self._redraw()  # the button stops loading even when the summary failed
        await self._reload()


class Copying:
    """Copies a recording's transcript, note or summary to the clipboard."""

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
    """Saves notes as files in the notes folder, which is asked for the first time."""

    def __init__(self, w: Window, chosen: Callable[[], None]) -> None:
        """`chosen` redraws what names the notes folder once another one is chosen."""
        self._w = w
        self._chosen = chosen

    async def save(self, run_id: str, folder: Path | None = None) -> None:
        """Save the note as a file in `folder`, else the latest; the first folder is asked for."""
        c = self._w.c
        if folder is None and c.notes.folder is None and not await self.choose_folder():
            return
        try:
            path = c.notes.save(run_id, folder=folder)
        except NoteExistsError as error:
            self._w.confirm.ask(
                f"{error} Replace it with this recording's note? What was added to it is lost.",
                lambda: c.notes.save(run_id, replace=True, folder=folder),
                label="Replace",
                then=self.saved,
            )
            return
        except USER_ERRORS as error:
            self._w.feedback.fail(error)
            return
        self.saved(path)

    async def save_elsewhere(self, run_id: str) -> None:
        """Ask for another folder, list it first and save the note in it."""
        if await self.choose_folder():
            await self.save(run_id)

    def saved(self, path: Path) -> None:
        self._w.feedback.notify(f"Saved {path.name} in {path.parent}.", kind="positive")
        self._chosen()  # the folder saved in comes first in the menus now

    async def choose_folder(self) -> bool:
        """Ask for the folder notes are saved in (an Obsidian vault, say); say if one was chosen."""
        c = self._w.c
        start = c.notes.folder or c.folder.path
        folder = await self._w.dialogs.pick_folder(start, "Folder for notes")
        if folder is None or not self._w.feedback.ok(lambda: c.notes.set_folder(folder)):
            return False
        self._chosen()  # the settings and the menus name the folder
        return True
