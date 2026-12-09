"""The title field of the recording shown: saved when left, dropped with Escape."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from nicegui import ui

from pyscribe.domain.notes import TITLE_MAX, clean_title
from pyscribe.ui.view.window import Window


@dataclass(slots=True)
class TitleEdit:
    """The title field of the shown recording, and whether the user is in the middle of it."""

    run_id: str
    saved: str
    field: ui.input
    focused: bool = False

    def busy(self) -> bool:
        return self.focused or str(self.field.value or "") != self.saved


class TitleField:
    """The shown recording's title, edited in place above its details."""

    def __init__(self, w: Window, relisted: Callable[[], None]) -> None:
        """`relisted` redraws the list of recordings, which shows a new title at once."""
        self._w = w
        self._relisted = relisted
        self.edit: TitleEdit | None = None

    @ui.refreshable_method
    def render(self) -> None:
        view = self._w.state.shown
        self.edit = None
        if view is None or self._w.state.several():
            return
        saved = view.notes.title or ""
        field = (
            ui.input(value=saved, placeholder=view.title)
            .props(f'borderless dense maxlength={TITLE_MAX} aria-label="Title"')
            .classes("title-input w-full -mb-3")
            .mark(f"title:{view.id}")
        )
        edit = self.edit = TitleEdit(view.id, saved, field)
        field.on("focus", lambda: setattr(edit, "focused", True))
        field.on("blur", lambda: self.rename(edit))
        field.on("keydown.enter", lambda: field.run_method("blur"))
        field.on("keydown.escape", lambda: self.revert(edit))

    def leave(self) -> None:
        """Save what is typed: it belongs to the recording being left."""
        if self.edit is not None:
            self.rename(self.edit)

    def rename(self, edit: TitleEdit) -> None:
        """Save the typed title if it differs from the saved one, and show what is saved."""
        edit.focused = False
        typed = clean_title(str(edit.field.value or ""))
        if typed != edit.saved and self._w.feedback.ok(
            lambda: self._w.c.actions.set_title(edit.run_id, typed)
        ):
            edit.saved = typed
            self.retitle(edit.run_id, typed)
        edit.field.set_value(edit.saved)

    @staticmethod
    def revert(edit: TitleEdit) -> None:
        """Drop what was typed and leave the field."""
        edit.field.set_value(edit.saved)
        _ = edit.field.run_method("blur")

    def retitle(self, run_id: str, title: str) -> None:
        """Show a new title in the list at once, without reading the folder."""
        state = self._w.state
        state.views = [
            replace(view, notes=view.notes.model_copy(update={"title": title or None}))
            if view.id == run_id
            else view
            for view in state.views
        ]
        self._relisted()
