"""Reading the recordings for the list, and keeping the selection as far as a new list allows."""

from collections.abc import Callable
from typing import Protocol

from nicegui import run

from pyscribe.domain.search import terms
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.selection import Selection
from pyscribe.ui.view.window import Window


class ShowRun(Protocol):
    def __call__(self, *, force: bool = False) -> None: ...


class Listing:
    """The window's copy of the recordings: read off the event loop, searched, kept selected."""

    def __init__(
        self,
        w: Window,
        selection: Selection,
        redraw: Callable[[], None],
        show_run: ShowRun,
    ) -> None:
        """`redraw` draws the list again; `show_run` the middle, forced or only if it changed."""
        self._w = w
        self._selection = selection
        self._redraw = redraw
        self._show_run = show_run
        self.reading = 0
        """Folder reads in flight; the window shows the older state until they are done."""
        self._reloads = 0
        self._searches = 0

    async def search(self, query: str) -> None:
        self._w.state.query = query.strip()
        await self.find()
        self.relist()

    async def find(self) -> None:
        """Search the recordings off the event loop, which reads the transcripts not read yet."""
        state = self._w.state
        self._searches += 1
        ticket = self._searches
        if not terms(state.query):
            state.hits = None
            return
        hits = await run.io_bound(self._w.c.search.find, state.query, list(state.views))
        if ticket == self._searches:  # else a newer search has its own answer on the way
            state.hits = hits

    def toggle_archived(self) -> None:
        self._w.state.show_archived = not self._w.state.show_archived
        self.relist()

    def relist(self) -> None:
        """Redraw the list, keeping selected what it still shows (see `keep_selection`)."""
        several = self._w.state.several()
        self.keep_selection(self._w.state.listed())
        self._redraw()
        if several:
            self._show_run(force=True)

    async def read(self) -> list[RunView] | None:
        """List the recordings off the event loop, which a big folder would block; None on error."""
        self.reading += 1
        try:
            return await run.io_bound(self._w.c.runs.views)
        except USER_ERRORS as error:
            self._w.feedback.fail(error)
            return None
        finally:
            self.reading -= 1

    def show(self, views: list[RunView] | None) -> None:
        self._w.state.listing_failed = views is None
        self._w.state.views = views or []

    async def refresh(self) -> None:
        """Read the folder again, then redraw the list and the selected recording."""
        self._reloads += 1
        ticket = self._reloads
        views = await self.read()
        if ticket != self._reloads:  # a newer read is on its way; this one may be out of date
            return
        before = self._w.state.listed()
        self.show(views)
        await self.find()
        self.keep_selection(before)
        self._redraw()
        self._show_run()

    def keep_selection(self, before: list[RunView]) -> None:
        """Keep what is selected as far as the new list allows.

        Several recordings stay selected as long as the list shows them. One recording stays
        shown until it is deleted, even where the list leaves it out (archived, or not found by
        the search); then the next older listed one is shown, else the newer one.
        """
        state = self._w.state
        if state.listing_failed:
            return
        listed = state.listed()
        if state.several():
            shown = {view.id for view in listed}
            state.marked = [run_id for run_id in state.marked if run_id in shown]
            if state.several():
                return
        current = state.marked[0] if state.marked else state.selected
        if current is not None and any(view.id == current for view in state.views):
            state.selected, state.marked = current, [current]
            return
        old = next((n for n, view in enumerate(before) if view.id == current), 0)
        if listed:
            self._selection.choose(listed[min(old, len(listed) - 1)].id)
        else:
            state.selected, state.marked = None, []
