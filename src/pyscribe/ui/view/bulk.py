"""Several recordings selected: actions on all of them, each saying how many it suits."""

from collections import Counter
from collections.abc import Awaitable, Callable
from functools import partial

from nicegui import run, ui

from pyscribe.ui.control.outcome import Outcome
from pyscribe.ui.control.views import RunView
from pyscribe.ui.formatting import count_label
from pyscribe.ui.view.commands import NoteSaving
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.window import Window


class BulkCommands:
    """Runs an action on several recordings and says what it did and what it skipped."""

    def __init__(
        self,
        w: Window,
        notes: NoteSaving,
        redraw: Callable[[], None],
        reload: Callable[[], Awaitable[None]],
    ) -> None:
        """`redraw` draws the middle again; `reload` reads the folder and redraws it all."""
        self._w = w
        self._notes = notes
        self._redraw = redraw
        self._reload = reload

    async def transcribe(self, run_ids: list[str]) -> None:
        await self.apply(
            lambda: self._w.c.several.transcribe(run_ids), "Queued {} for transcription."
        )

    async def archive(self, run_ids: list[str], *, archived: bool) -> None:
        await self.apply(
            lambda: self._w.c.several.set_archived(run_ids, archived=archived),
            "Archived {}." if archived else "Took {} out of the archive.",
        )

    async def save_notes(self, run_ids: list[str]) -> None:
        c = self._w.c
        if c.notes.folder is None and not await self._notes.choose_folder():
            return
        await self.apply(
            lambda: c.notes.save_all(run_ids), f"Saved the notes of {{}} in {c.notes.folder}."
        )

    def delete_audio(self, run_ids: list[str]) -> None:
        self._w.confirm.ask(
            f"Delete the audio files of {count_label(len(run_ids), 'recording')}? Their "
            "transcripts stay, but they cannot be transcribed again. This cannot be undone.",
            lambda: self._w.c.several.delete_audio(run_ids),
            then=lambda outcome: self.report(outcome, "Deleted the audio of {}."),
        )

    def delete(self, run_ids: list[str]) -> None:
        self._w.confirm.ask(
            f"Delete {count_label(len(run_ids), 'recording')} with their audio and transcripts? "
            "This cannot be undone.",
            lambda: self._w.c.several.delete(run_ids),
            then=lambda outcome: self.report(outcome, "Deleted {}."),
        )

    async def summarize(self, run_ids: list[str]) -> None:
        """Summarize one recording after another; the first failure stops the rest.

        A failure such as a Claude that is not logged in would fail every one of them alike.
        """
        summarizing = self._w.state.summarizing
        waiting = [run_id for run_id in run_ids if run_id not in summarizing]
        summarizing.update(waiting)
        self._redraw()
        done = 0
        try:
            for run_id in waiting:
                await run.io_bound(self._w.c.summaries.summarize, run_id)
                done += 1
                summarizing.discard(run_id)
                await self._reload()
        except USER_ERRORS as error:
            self._w.feedback.fail(
                error, persistent=True, before=f"Summarized {done} of {len(waiting)}: "
            )
        else:
            self._w.feedback.notify(
                f"Summarized {count_label(done, 'recording')}.", kind="positive"
            )
        finally:
            summarizing.difference_update(waiting)
            self._redraw()
        await self._reload()

    async def apply(self, action: Callable[[], Outcome], done: str) -> None:
        """Run an action on several recordings off the event loop, and say what it did."""
        outcome = await self._w.background.offload(action)
        if outcome is not None:
            self.report(outcome, done)
        await self._reload()

    def report(self, outcome: Outcome, done: str) -> None:
        """Say what an action on several did (`done` holds a {} for the count) and skipped."""
        parts = [done.format(count_label(len(outcome.done), "recording"))] if outcome.done else []
        reasons = Counter(reason for _, reason in outcome.skipped)
        parts += [f"{count_label(n, 'recording')} skipped: {why}" for why, n in reasons.items()]
        text = " ".join(parts) or "Nothing to do: the selected recordings changed meanwhile."
        if outcome.skipped:
            self._w.feedback.notify(text, kind="warning", timeout=0, close_button="OK")
        else:
            self._w.feedback.notify(text, kind="positive")


class BulkView:
    """The middle of the window while several recordings are selected."""

    def __init__(self, w: Window, commands: BulkCommands, clear: Callable[[], None]) -> None:
        """`clear` leaves one recording selected."""
        self._w = w
        self._commands = commands
        self._clear = clear

    def render(self) -> None:
        views = self._w.state.marked_views()
        commands = self._commands
        with ui.column().classes("w-full gap-3 pt-2").mark("bulk"):
            with ui.row().classes("items-center w-full no-wrap"):
                ui.label(f"{count_label(len(views), 'recording')} selected").classes(
                    "text-xl font-semibold"
                ).mark("bulk-count")
                ui.space()
                ui.button("Clear selection", icon="close", on_click=self._clear).props(
                    "outline no-caps"
                ).mark("bulk-clear")
            ui.label(
                "Ctrl-click (Cmd-click on a Mac) adds or removes a recording, Shift-click selects "
                "a range. Each action is done to the recordings it suits; its number says how many."
            ).classes("text-sm ps-muted")
            with ui.row().classes("w-full items-center gap-2"):
                self.button("Transcribe", "subtitles", _transcribable, commands.transcribe)
                self.button("Summarize", "auto_awesome", _summarizable, commands.summarize)
                self.button("Save notes", "description", _notable, commands.save_notes)
                self.button(
                    "Archive", "archive", _archivable, partial(commands.archive, archived=True)
                )
                if any(v.archived for v in views):
                    self.button(
                        "Unarchive",
                        "unarchive",
                        _archived,
                        partial(commands.archive, archived=False),
                    )
                ui.space()
                self.button("Delete audio", "music_off", _audio_deletable, commands.delete_audio)
                self.button("Delete", "delete", _deletable, commands.delete)

    def button(
        self,
        label: str,
        icon: str,
        suits: Callable[[RunView], bool],
        action: Callable[[list[str]], object],
    ) -> None:
        marked = self._w.state.marked_views
        count = sum(suits(view) for view in marked())
        key = label.lower().replace(" ", "-")
        ui.button(
            f"{label} ({count})",
            icon=icon,
            on_click=lambda: action([v.id for v in marked() if suits(v)]),
        ).props("outline no-caps").mark(f"bulk-{key}").set_enabled(count > 0)


# Which selected recordings an action on several suits; the controller decides in the end.


def _transcribable(view: RunView) -> bool:
    return view.has_audio and not view.transcribed and not view.busy


def _summarizable(view: RunView) -> bool:
    return view.transcribed and view.notes.summary is None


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
