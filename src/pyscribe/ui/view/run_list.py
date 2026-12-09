"""The recordings pane: search, the list with archived ones on request, and the save folder."""

from functools import partial

from nicegui import run, ui

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.search import Snippet
from pyscribe.ui.control.views import RunView
from pyscribe.ui.formatting import count_label, running_text, status_text
from pyscribe.ui.theme import badge_class
from pyscribe.ui.view.describe import counts, snippet_parts, when
from pyscribe.ui.view.elements import listbox, mark_selected, operable
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.listing import Listing
from pyscribe.ui.view.selection import CLICK_KEYS, Selection
from pyscribe.ui.view.window import Window

LTR_MARK = "\u200e"
LISTING_FAILED = "The recordings could not be listed. Check the folder, then press Reload."


class RunList:
    """The left pane; its entries keep their elements while the selection changes."""

    def __init__(
        self,
        w: Window,
        items: dict[str, ui.element],
        selection: Selection,
        listing: Listing,
    ) -> None:
        """`items` is filled with the entries by recording, for the selection to mark them."""
        self._w = w
        self.items = items
        self._selection = selection
        self._listing = listing
        self.badges: dict[str, ui.badge] = {}

    def render(self) -> None:
        with ui.column().classes("w-full h-full gap-2 no-wrap"):
            with ui.row().classes("items-center w-full no-wrap"):
                ui.label("Recordings").classes("ps-section")
                ui.space()
                self._reload = ui.button(icon="refresh", on_click=self._listing.refresh)
                self._reload.props(
                    'outline round dense size=sm aria-label="Reload the folder"'
                ).mark("refresh-runs").tooltip("Reload the folder")
                ui.button(icon="upload_file", on_click=self.add_file).props(
                    'outline round dense size=sm aria-label="Add an audio or video file"'
                ).mark("add-file").tooltip("Add an audio or video file")
            ui.input(
                placeholder="Search titles, notes and transcripts",
                value=self._w.state.query,
                on_change=lambda e: self._listing.search(str(e.value or "")),
            ).props('dense outlined clearable debounce=250 aria-label="Search recordings"').classes(
                "w-full"
            ).mark("search")
            with ui.column().classes("w-full gap-1 grow overflow-auto no-wrap"):
                self.entries()
            self.folder()

    @ui.refreshable_method
    def entries(self) -> None:
        self.items.clear()
        self.badges.clear()
        state = self._w.state
        if state.listing_failed:
            ui.label(LISTING_FAILED).classes("text-sm ps-error p-2")
            return
        if not state.views:
            ui.label("Nothing recorded yet. Pick devices on the right and press Record.").classes(
                "text-sm ps-muted p-2"
            )
            return
        matches = state.matches()
        active = [v for v in matches if not v.archived]
        archived = [v for v in matches if v.archived]
        if not active and not (archived and state.show_archived):
            empty = "No recording matches." if state.query else "Every recording is archived."
            ui.label(empty).classes("text-sm ps-muted p-2")
        if active:
            with listbox("Recordings"):
                for view in active:
                    self.item(view)
        if not archived:
            return
        ui.button(
            "Hide archived"
            if state.show_archived
            else f"Show {count_label(len(archived), 'archived recording')}",
            icon="inventory_2",
            on_click=self._listing.toggle_archived,
        ).props("outline dense no-caps").classes("w-full ps-muted").mark("show-archived")
        if state.show_archived:
            with listbox("Archived recordings"):
                for view in archived:
                    self.item(view)

    def item(self, view: RunView) -> None:
        text = status_text(view.info, view.status, recording=view.recording)
        item = ui.element("div").classes("run-item").mark(f"run:{view.id}")
        operable(item, partial(self._selection.pick, view.id), role="option", keys=CLICK_KEYS)
        mark_selected(item, selected=view.id in self._w.state.marked)
        self.items[view.id] = item
        with item, ui.row().classes("items-center no-wrap gap-2 w-full"):
            with ui.column().classes("gap-0 min-w-0 flex-1"):
                label = ui.label(view.title).classes("run-title ellipsis w-full")
                label.props["title"] = view.title  # the browser's own tip, for a cut-off title
                ui.label(when(view)).classes("text-xs ps-muted")
                hit = self._w.state.hit(view.id)
                if hit is not None and hit.snippet is not None:
                    self.snippet(view.id, hit.snippet)
                if (counted := counts(view)) is not None:
                    ui.label(counted).classes("text-xs ps-muted").mark(f"counts:{view.id}")
            self.badges[view.id] = (
                ui.badge(text, color=None)
                .props("rounded")
                .classes(badge_class(text.split()[0]))
                .mark(f"status:{view.id}")
            )

    def snippet(self, run_id: str, snippet: Snippet) -> None:
        """Show where the search found a recording, its words in bold."""
        line = ui.element("div").classes("text-xs ps-muted ellipsis-2-lines w-full")
        with line.mark(f"snippet:{run_id}"):
            for text, found in snippet_parts(snippet):
                part = ui.label(text).classes("inline whitespace-pre-wrap")
                if found:
                    part.classes("font-semibold").mark(f"snippet-mark:{run_id}")

    def show_reading(self, *, reading: bool) -> None:
        """Spin the reload button while the folder is read: a big one takes a moment."""
        if reading:
            self._reload.props(add="loading")
        else:
            self._reload.props(remove="loading")

    def update_badges(self, statuses: dict[str, JobStatus]) -> None:
        """Show how far each running transcription is, without redrawing the list."""
        for run_id, current in statuses.items():
            badge = self.badges.get(run_id)
            if badge is not None and current.state is JobState.RUNNING:
                badge.set_text(running_text(current.progress))

    @ui.refreshable_method
    def folder(self) -> None:
        c = self._w.c
        with ui.row().classes("items-center w-full no-wrap gap-1 pt-2"):
            ui.icon("folder").classes("ps-muted")
            folder = str(c.folder.path)
            # rtl keeps the end of a long path visible; the marks keep its slashes and brackets
            # in place, which right-to-left text would move to the other end.
            ui.label(LTR_MARK + folder + LTR_MARK).classes(
                "text-xs ps-muted ellipsis min-w-0 flex-1"
            ).style("direction: rtl; text-align: left").tooltip(folder).mark("save-dir")
            ui.button("Change", on_click=self.browse).props("outline dense no-caps size=sm").mark(
                "browse"
            ).set_enabled(c.recording.status().state is RecorderState.IDLE)

    async def browse(self) -> None:
        c = self._w.c
        folder = await self._w.dialogs.pick_folder(c.folder.path, "Folder for recordings")
        if folder is not None:
            self._w.feedback.guard(lambda: c.folder.change(folder))
            _ = self.folder.refresh()
            await self._listing.refresh()

    async def add_file(self) -> None:
        source = await self._w.dialogs.pick_audio_file()
        if source is None:
            return
        feedback = self._w.feedback
        with feedback.client:
            adding = ui.notification(f"Adding {source.name} ...", spinner=True, timeout=None)
        try:
            saved = await run.io_bound(self._w.c.actions.import_file, source)
        except USER_ERRORS as error:
            feedback.fail(error)
        else:
            self._selection.choose(saved.info.id)
            feedback.notify(
                f"Added {source.name}. {saved.problem or ''}".strip(),
                kind="warning" if saved.problem else "positive",
                timeout=0 if saved.problem else 5000,
                close_button="OK" if saved.problem else False,
            )
        finally:
            adding.dismiss()
        await self._listing.refresh()
