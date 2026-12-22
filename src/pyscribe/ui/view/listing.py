from collections.abc import Callable
from typing import Protocol

from nicegui import run

from pyscribe.domain.search import terms
from pyscribe.ui.control.automation import BeingSummarized
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.selection import Selection
from pyscribe.ui.view.window import Window


class ShowRun(Protocol):
    def __call__(self, *, force: bool = False) -> None: ...


class Listing:
    def __init__(
        self,
        w: Window,
        selection: Selection,
        redraw: Callable[[], None],
        show_run: ShowRun,
    ) -> None:
        self._w = w
        self._selection = selection
        self._redraw = redraw
        self._show_run = show_run
        self.reading = 0
        self._reloads = 0
        self._searches = 0

    async def search(self, query: str) -> None:
        self._w.state.query = query.strip()
        await self.find()
        self.relist()

    async def find(self) -> None:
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
        several = self._w.state.several()
        self.keep_selection(self._w.state.listed())
        self._redraw()
        if several:
            self._show_run(force=True)

    async def read(self) -> list[RunView] | None:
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

    def show_automatic(self, summarized: BeingSummarized | None) -> None:
        if summarized != self._w.state.automatic:
            self._w.state.automatic = summarized
            self._redraw()

    async def refresh(self) -> None:
        self._reloads += 1
        ticket = self._reloads
        views = await self.read()
        if ticket != self._reloads:  # a newer read is on its way; this one may be out of date
            return
        state = self._w.state
        before, shown = state.listed(), (state.views, state.hits, state.listing_failed)
        self.show(views)
        await self.find()
        self.keep_selection(before)
        if (state.views, state.hits, state.listing_failed) != shown:
            self._redraw()  # an unchanged list keeps its elements, and with them the focus
        self._show_run()

    def keep_selection(self, before: list[RunView]) -> None:
        # One recording stays shown until it is deleted, even where the list leaves it out
        # (archived, or not found by the search).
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
