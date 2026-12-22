from collections import Counter
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path

from nicegui import run, ui

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.storage.runs import RunStoreError
from pyscribe.ui.control.outcome import Outcome
from pyscribe.ui.control.state import AlreadySummarizingError
from pyscribe.ui.control.views import RunView
from pyscribe.ui.formatting import count_label
from pyscribe.ui.view.commands import NoteSaving
from pyscribe.ui.view.elements import folder_items, menu, menu_label, text_button
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.window import Window

CHANGED_MEANWHILE = "Nothing to do: the selected recordings changed meanwhile."


class BulkCommands:
    def __init__(
        self,
        w: Window,
        notes: NoteSaving,
        redraw: Callable[[], None],
        reload: Callable[[], Awaitable[None]],
    ) -> None:
        self._w = w
        self._notes = notes
        self._redraw = redraw
        self._reload = reload

    async def transcribe(self, run_ids: list[str]) -> None:
        await self.apply(
            lambda: self._w.c.several.transcribe(run_ids),
            lambda counted: f"Queued {counted} for transcription.",
        )

    async def archive(self, run_ids: list[str], *, archived: bool) -> None:
        await self.apply(
            lambda: self._w.c.several.set_archived(run_ids, archived=archived),
            (lambda counted: f"Archived {counted}.")
            if archived
            else (lambda counted: f"Took {counted} out of the archive."),
        )

    async def save_notes(self, run_ids: list[str], folder: Path) -> None:
        await self.apply(
            lambda: self._w.c.notes.save_all(run_ids, folder),
            lambda counted: f"Saved the notes of {counted} in {folder}.",
        )

    async def save_notes_elsewhere(self, run_ids: list[str]) -> None:
        folder = await self._notes.pick_notes_folder()
        if folder is not None:
            await self.save_notes(run_ids, folder)

    def delete_audio(self, run_ids: list[str]) -> None:
        self._w.confirm.ask(
            f"Delete the audio of {count_label(len(run_ids), 'recording')}?",
            "Their transcripts stay, but they cannot be transcribed again. This cannot be undone.",
            lambda: self._w.c.several.delete_audio(run_ids),
            then=lambda outcome: self.report(
                outcome, lambda counted: f"Deleted the audio of {counted}."
            ),
        )

    def delete(self, run_ids: list[str]) -> None:
        self._w.confirm.ask(
            f"Delete {count_label(len(run_ids), 'recording')}?",
            "Their audio, transcripts and summaries go with them. This cannot be undone.",
            lambda: self._w.c.several.delete(run_ids),
            then=lambda outcome: self.report(outcome, lambda counted: f"Deleted {counted}."),
        )

    async def summarize(self, run_ids: list[str]) -> None:
        # A failure such as a Claude that is not logged in would fail every one of them alike.
        summarizing = self._w.state.summarizing
        waiting = [run_id for run_id in run_ids if run_id not in summarizing]
        summarizing.update(waiting)
        self._redraw()
        done: list[str] = []
        skipped: list[tuple[str, str]] = []
        try:
            for run_id in waiting:
                try:
                    await run.io_bound(self._w.c.summaries.summarize_missing, run_id)
                    done.append(run_id)
                except AlreadySummarizingError:
                    pass  # its automatic summary is written or on the way
                except (InvalidTransitionError, RunStoreError) as error:
                    skipped.append((run_id, str(error)))
                summarizing.discard(run_id)
                await self._reload()
        except USER_ERRORS as error:
            self._w.feedback.fail(
                error, persistent=True, before=f"Summarized {len(done)} of {len(waiting)}: "
            )
        else:
            self.report(
                Outcome((*done,), (*skipped,)),
                lambda counted: f"Summarized {counted}.",
                nothing="Nothing to do: the summary is written already or on its way.",
            )
        finally:
            summarizing.difference_update(waiting)
            self._redraw()
        await self._reload()

    async def apply(self, action: Callable[[], Outcome], done: Callable[[str], str]) -> None:
        outcome = await self._w.background.offload(action)
        if outcome is not None:
            self.report(outcome, done)
        await self._reload()

    def report(
        self, outcome: Outcome, done: Callable[[str], str], *, nothing: str = CHANGED_MEANWHILE
    ) -> None:
        parts = [done(count_label(len(outcome.done), "recording"))] if outcome.done else []
        reasons = Counter(reason for _, reason in outcome.skipped)
        parts += [f"{count_label(n, 'recording')} skipped: {why}" for why, n in reasons.items()]
        text = " ".join(parts) or nothing
        if outcome.skipped:
            self._w.feedback.notify(text, kind="warning", timeout=0, close_button="OK")
        else:
            self._w.feedback.notify(text, kind="positive")


class BulkView:
    def __init__(self, w: Window, commands: BulkCommands, clear: Callable[[], None]) -> None:
        self._w = w
        self._commands = commands
        self._clear = clear

    def render(self) -> None:
        views = self._w.state.marked_views()
        commands = self._commands
        with ui.column().classes("w-full gap-3").mark("bulk"):
            with ui.row().classes("items-center w-full no-wrap"):
                ui.label(f"{count_label(len(views), 'recording')} selected").classes(
                    "text-2xl font-bold tracking-tight"
                ).mark("bulk-count")
                ui.space()
                text_button("Clear selection", self._clear).mark("bulk-clear")
            ui.label(
                "Ctrl-click (Cmd-click on a Mac) adds or removes a recording, Shift-click selects "
                "a range. Each action is done to the recordings it suits; its number says how many."
            ).classes("ps-muted")
            with ui.row().classes("w-full items-center gap-2 pt-2"):
                self.button("Transcribe", _transcribable, commands.transcribe)
                self.button("Summarize", _summarizable, commands.summarize)
                self.save_notes()
                self.button("Archive", _archivable, partial(commands.archive, archived=True))
                if any(v.archived for v in views):
                    self.button("Unarchive", _archived, partial(commands.archive, archived=False))
                ui.space()
                with ui.row().classes("items-center no-wrap gap-2"):
                    self.button(
                        "Delete audio", _audio_deletable, commands.delete_audio, danger=True
                    )
                    self.button("Delete", _deletable, commands.delete, danger=True)

    def save_notes(self) -> None:
        notable = [v.id for v in self._w.state.marked_views() if _notable(v)]
        button = text_button(f"Save notes ({len(notable)})").props("icon-right=expand_more")
        button.mark("bulk-save-notes").set_enabled(bool(notable))
        with menu(button):
            menu_label("Save the notes as Markdown in")
            folder_items(
                self._w.c.notes.folders,
                partial(self._commands.save_notes, notable),
                partial(self._commands.save_notes_elsewhere, notable),
                marker="bulk-save-md",
                other_marker="bulk-notes-dir",
            )

    def button(
        self,
        label: str,
        suits: Callable[[RunView], bool],
        action: Callable[[list[str]], object],
        *,
        danger: bool = False,
    ) -> None:
        marked = self._w.state.marked_views
        count = sum(suits(view) for view in marked())
        key = label.lower().replace(" ", "-")
        text_button(
            f"{label} ({count})",
            lambda: action([v.id for v in marked() if suits(v)]),
            look="remove" if danger else "quiet",
        ).mark(f"bulk-{key}").set_enabled(count > 0)


def _transcribable(view: RunView) -> bool:
    return view.has_audio and not view.transcribed and not view.busy


def _summarizable(view: RunView) -> bool:
    return view.transcribed and view.notes.summary is None and not view.busy


def _notable(view: RunView) -> bool:
    return view.transcribed or view.notes.summary is not None


def _archivable(view: RunView) -> bool:
    return not view.archived and view.recording is None


def _archived(view: RunView) -> bool:
    return view.archived


def _audio_deletable(view: RunView) -> bool:
    return view.transcribed and view.has_audio and not view.busy


def _deletable(view: RunView) -> bool:
    return not view.busy
