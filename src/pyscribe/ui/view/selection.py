"""Which recordings are selected: a click selects one, Ctrl adds or removes, Shift a range."""

from collections.abc import Callable

from nicegui import ui
from nicegui.events import GenericEventArguments

from pyscribe.ui.view.elements import mark_selected
from pyscribe.ui.view.title import TitleField
from pyscribe.ui.view.window import Window

CLICK_KEYS = ("ctrlKey", "metaKey", "shiftKey")
"""Modifier keys of a click in the list: Ctrl (Cmd on a Mac) adds or removes, Shift a range."""


class Selection:
    """Changes the selection and marks it in the list, whose entries keep their elements."""

    def __init__(
        self,
        w: Window,
        items: dict[str, ui.element],
        title: TitleField,
        reshow: Callable[[], None],
    ) -> None:
        """`items` are the list's entries by recording; `reshow` redraws the middle."""
        self._w = w
        self._items = items
        self._title = title
        self._reshow = reshow

    def pick(self, run_id: str, event: GenericEventArguments) -> None:
        """Select as a click in the list does.

        A plain click selects that recording alone; with Ctrl (Cmd on a Mac) it adds or removes
        it; with Shift it selects the range from the recording clicked before.
        """
        keys = event.args if isinstance(event.args, dict) else {}
        if keys.get("shiftKey"):
            self.mark_range(run_id)
        elif keys.get("ctrlKey") or keys.get("metaKey"):
            self.toggle_mark(run_id)
        else:
            self.select(run_id)

    def select(self, run_id: str) -> None:
        self.choose(run_id)
        self._reshow()

    def toggle_mark(self, run_id: str) -> None:
        state = self._w.state
        before = list(state.marked)
        if run_id not in state.marked:
            state.marked.append(run_id)
        elif state.several():  # the last one stays selected
            state.marked.remove(run_id)
        state.anchor = run_id
        self.show_marks(before)

    def mark_range(self, run_id: str) -> None:
        state = self._w.state
        listed = [view.id for view in state.listed()]
        if state.anchor not in listed:  # archived and hidden, or out of the search, since
            self.select(run_id)
            return
        first, last = sorted((listed.index(state.anchor), listed.index(run_id)))
        before, state.marked = state.marked, listed[first : last + 1]
        self.show_marks(before)

    def show_marks(self, before: list[str]) -> None:
        """Mark the entries that changed; show the one recording selected, or actions on several."""
        self.paint_marks(before)
        if not self._w.state.several():
            self.select(self._w.state.marked[0])
            return
        self._title.leave()
        self._reshow()

    def clear_marks(self) -> None:
        """Keep the recording clicked last selected, or else the first one."""
        state = self._w.state
        self.select(state.anchor if state.anchor in state.marked else state.marked[0])

    def choose(self, run_id: str) -> None:
        """Select one recording; the list is not rebuilt, so it keeps its scroll."""
        self._title.leave()
        state = self._w.state
        before = state.marked
        state.selected = state.anchor = run_id
        state.marked = [run_id]
        self.paint_marks(before)

    def paint_marks(self, before: list[str]) -> None:
        """Mark the entries whose selection changed; the others keep how they look."""
        for run_id in set(before) ^ set(self._w.state.marked):
            item = self._items.get(run_id)
            if item is not None:
                mark_selected(item, selected=run_id in self._w.state.marked)
