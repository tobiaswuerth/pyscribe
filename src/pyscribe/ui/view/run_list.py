from collections.abc import Callable
from functools import partial

from nicegui import run, ui

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.search import Hit, Snippet
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.control.stages import StageState, stage_states
from pyscribe.ui.control.views import RunView
from pyscribe.ui.formatting import count_label, percent
from pyscribe.ui.view.describe import shown_title, snippet_parts, sources, when
from pyscribe.ui.view.elements import icon_button, listbox, mark_selected, operable
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.listing import Listing
from pyscribe.ui.view.run_menu import RunMenu
from pyscribe.ui.view.selection import CLICK_KEYS, Selection
from pyscribe.ui.view.window import Window

LISTING_FAILED = "The recordings could not be listed. Check the folder in the settings."
_SHOWN_STATES = frozenset({"done", "failed", "recording", "paused", "running"})
"""What the list shows of a step; the next one waits in grey there, as pending ones do."""


def running_figure(status: JobStatus | None) -> str:
    if status is None or status.state not in {JobState.QUEUED, JobState.RUNNING}:
        return ""
    return percent(status.progress) if status.state is JobState.RUNNING else "Queued"


def stage_dots(states: tuple[StageState, ...]) -> None:
    with ui.element("span").classes("ps-mini").props("aria-hidden=true"):
        for number, state in enumerate(states):
            ui.element("i").classes(state if state in _SHOWN_STATES else "")
            if number < len(states) - 1:
                ui.element("b").classes("done" if states[number + 1] == "done" else "")


def facts(view: RunView, *, year: int) -> None:
    shown: list[tuple[str, str, str, str]] = []
    if not view.title_is_date:
        shown.append(("", when(view, year=year), "", ""))
    if view.info is not None:
        shown.append(("schedule", format_duration(view.info.duration_s), "", ""))
    counted = view.status.counts if view.status else None
    if counted is not None and counted.speakers:
        speakers = count_label(counted.speakers, "speaker")
        shown.append(("group", str(counted.speakers), f"counts:{view.id}", speakers))
    for number, (icon, text, marker, tip) in enumerate(shown):
        if number:
            ui.label("\u00b7")
        if icon:
            ui.icon(icon).classes("text-xs")
        label = ui.label(text)
        if marker:
            label.mark(marker).props["title"] = tip


def snippet(run_id: str, found_in: Snippet) -> None:
    line = ui.element("div").classes("text-xs ps-muted ellipsis-2-lines w-full pt-0.5")
    with line.mark(f"snippet:{run_id}"):
        for text, found in snippet_parts(found_in):
            part = ui.label(text).classes("inline whitespace-pre-wrap")
            if found:
                part.classes("font-semibold").mark(f"snippet-mark:{run_id}")


def _empty(query: str, *, archived: bool) -> str:
    if not query:
        return "Every recording is archived."
    return "Only archived recordings match." if archived else "No recording matches."


class RunList:
    def __init__(
        self,
        w: Window,
        items: dict[str, ui.element],
        selection: Selection,
        listing: Listing,
        run_menu: RunMenu,
    ) -> None:
        self._w = w
        self.items = items
        self._selection = selection
        self._listing = listing
        self._menu = run_menu
        self.figures: dict[str, ui.label] = {}
        self._recording: set[str] = set()

    def render(self, collapse: Callable[[], None]) -> None:
        with ui.element("div").classes("ps-panel-head"):
            ui.label("PyScribe").classes("ps-panel-title")
            ui.space()
            icon_button("add", "Add an audio or video file", self.add_file).mark("add-file")
            icon_button("view_sidebar", "Hide the recordings", collapse).classes(
                "-scale-x-100"
            ).mark("collapse-recordings")
        with ui.element("div").classes("px-3 pb-2.5 flex-none"):
            self._search = (
                ui.input(
                    placeholder="Search",
                    value=self._w.state.query,
                    on_change=lambda e: self._listing.search(str(e.value or "")),
                )
                .props(
                    'dense borderless clearable debounce=250 aria-label="Search titles, notes and '
                    'transcripts"'
                )
                .classes("ps-search w-full")
                .mark("search")
            )
        with ui.column().classes("w-full flex-1 min-h-0 overflow-auto px-2 pb-2.5 gap-0.5 no-wrap"):
            self.entries()
        self.archived()

    def rail(self, expand: Callable[[], None]) -> None:
        with ui.element("div").classes("ps-rail"):
            icon_button("view_sidebar", "Show the recordings", expand).classes("-scale-x-100").mark(
                "expand-recordings"
            )
            icon_button("add", "Add an audio or video file", self.add_file).mark("add-file")

    @ui.refreshable_method
    def entries(self) -> None:
        self.items.clear()
        self.figures.clear()
        self._recording.clear()
        state = self._w.state
        if state.listing_failed:
            ui.label(LISTING_FAILED).classes("text-sm ps-error p-2")
            return
        if not state.views:
            ui.label(
                "Nothing recorded yet. Choose the inputs on the right and press Record."
            ).classes("text-sm ps-muted p-2")
            return
        matches = state.matches()
        hits, marked = state.hits_by_id(), frozenset(state.marked)
        active = [v for v in matches if not v.archived]
        archived = [v for v in matches if v.archived]
        if not active and not (archived and state.show_archived):
            ui.label(_empty(state.query, archived=bool(archived))).classes("text-sm ps-muted p-2")
        if active:
            with listbox("Recordings"):
                for view in active:
                    self.item(view, hits=hits, marked=marked)
        if archived and state.show_archived:
            head = ui.label("Archived").classes("ps-label ps-divided")
            head.mark("archived-head")
            with listbox("Archived recordings"):
                for view in archived:
                    self.item(view, hits=hits, marked=marked)

    @ui.refreshable_method
    def archived(self) -> None:
        state = self._w.state
        count = sum(view.archived for view in state.matches())
        if not count:
            return
        with ui.element("div").classes("ps-panel-foot"):
            ui.button(
                f"Archived  {count}",
                icon="inventory_2",
                on_click=self._listing.toggle_archived,
                color=None,
            ).props("unelevated no-caps align=left").classes(
                "ps-row" + (" ps-on-view" if state.show_archived else "")
            ).mark("show-archived")

    def item(self, view: RunView, *, hits: dict[str, Hit], marked: frozenset[str]) -> None:
        states = stage_states(view, summarizing=self._w.summarizing(view.id))
        item = ui.element("div").classes("ps-run" + (" live" if view.recording else ""))
        item.mark(f"run:{view.id}")
        operable(item, partial(self._selection.pick, view.id), role="option", keys=CLICK_KEYS)
        mark_selected(item, selected=view.id in marked)
        self.items[view.id] = item
        year = self._w.c.now().year
        if view.recording is None:
            with item, ui.context_menu().classes("ps-menu").mark(f"list-menu:{view.id}"):
                self._menu.items(view, prefix="list-")
        with item, ui.column().classes("gap-0 min-w-0 flex-1"):
            with ui.row().classes("items-center no-wrap gap-2.5 w-full"):
                title = shown_title(view, year=year)
                label = ui.label(title).classes("ps-run-title flex-1 min-w-0")
                label.props["title"] = title  # the browser's own tip, for a cut-off title
                stage_dots(states)
            self.subtitle(view, year=year)
            hit = hits.get(view.id)
            if hit is not None and hit.snippet is not None:
                snippet(view.id, hit.snippet)

    def subtitle(self, view: RunView, *, year: int) -> None:
        with ui.element("div").classes("ps-run-sub"):
            if view.recording is not None and view.info is not None:
                ui.label(sources(view.info))
            else:
                facts(view, year=year)
            figure = ui.label(running_figure(view.status)).classes("ps-run-figure")
            figure.classes("ps-error" if view.recording else "ps-accent")
            self.figures[view.id] = figure.mark(f"status:{view.id}")
            if view.recording is not None:
                self._recording.add(view.id)

    def show_reading(self, *, reading: bool) -> None:
        if reading:
            self._search.props(add="loading")
        else:
            self._search.props(remove="loading")

    def update_figures(self, statuses: dict[str, JobStatus], clock: str) -> None:
        for run_id in self._recording:
            self.figures[run_id].set_text(clock)
        for run_id, status in statuses.items():
            if run_id in self.figures:
                self.figures[run_id].set_text(running_figure(status))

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
