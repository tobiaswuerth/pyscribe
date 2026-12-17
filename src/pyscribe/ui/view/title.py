from collections.abc import Callable
from dataclasses import dataclass, replace

from nicegui import ui

from pyscribe.domain.notes import TITLE_MAX, clean_title
from pyscribe.ui.view.describe import shown_title
from pyscribe.ui.view.window import Window


@dataclass(slots=True)
class TitleEdit:
    run_id: str
    saved: str
    field: ui.input
    focused: bool = False

    def busy(self) -> bool:
        return self.focused or str(self.field.value or "") != self.saved


class TitleField:
    def __init__(self, w: Window, relisted: Callable[[], None]) -> None:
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
            ui.input(value=saved, placeholder=shown_title(view, year=self._w.c.now().year))
            .props(f'borderless dense maxlength={TITLE_MAX} aria-label="Title"')
            .classes("ps-title w-full")
            .mark(f"title:{view.id}")
        )
        edit = self.edit = TitleEdit(view.id, saved, field)
        field.on("focus", lambda: setattr(edit, "focused", True))
        field.on("blur", lambda: self.rename(edit))
        field.on("keydown.enter", lambda: field.run_method("blur"))
        field.on("keydown.escape", lambda: self.revert(edit))

    def leave(self) -> None:
        # It belongs to the recording being left.
        if self.edit is not None:
            self.rename(self.edit)

    def rename(self, edit: TitleEdit) -> None:
        edit.focused = False
        typed = clean_title(str(edit.field.value or ""))
        if typed != edit.saved:
            if not self._w.feedback.ok(lambda: self._w.c.actions.set_title(edit.run_id, typed)):
                return
            edit.saved = typed
            self.retitle(edit.run_id, typed)
        edit.field.set_value(edit.saved)

    @staticmethod
    def revert(edit: TitleEdit) -> None:
        edit.field.set_value(edit.saved)
        _ = edit.field.run_method("blur")

    def retitle(self, run_id: str, title: str) -> None:
        state = self._w.state
        state.views = [
            replace(view, notes=view.notes.model_copy(update={"title": title or None}))
            if view.id == run_id
            else view
            for view in state.views
        ]
        self._relisted()
