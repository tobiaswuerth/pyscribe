from dataclasses import dataclass

from nicegui import ui

from pyscribe.domain.notes import USER_NOTES_MAX
from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.edits import FieldEdit
from pyscribe.ui.view.title import TitleField
from pyscribe.ui.view.window import Window

PLACEHOLDER = "Your own notes, or a chat from the meeting pasted here"
USED = "The summary takes your notes into account. They stay with this recording, not in the note."


class UserNotesField:
    def __init__(self, w: Window) -> None:
        self._w = w
        self.edit: FieldEdit | None = None

    def render(self, view: RunView) -> None:
        saved = view.notes.user_notes
        field = (
            ui.textarea(value=saved, placeholder=PLACEHOLDER)
            .props(f'outlined maxlength={USER_NOTES_MAX} aria-label="Your notes"')
            .classes("ps-user-notes w-full pt-3")
            .mark(f"user-notes:{view.id}")
        )
        edit = self.edit = FieldEdit(view.id, saved, field)
        field.on("focus", lambda: setattr(edit, "focused", True))
        field.on("blur", lambda: self.save(edit))
        ui.label(USED).classes("text-xs ps-muted pt-1")

    def busy(self, run_id: str) -> bool:
        return self.edit is not None and self.edit.run_id == run_id and self.edit.busy()

    def leave(self) -> None:
        if self.edit is not None:
            self.save(self.edit)

    def not_shown(self) -> None:
        self.edit = None

    def save(self, edit: FieldEdit) -> None:
        edit.focused = False
        typed = str(edit.field.value or "")
        if typed.strip() != edit.saved:
            saved = self._w.feedback.guard(
                lambda: self._w.c.actions.set_user_notes(edit.run_id, typed)
            )
            if saved is None:  # refused: the text stays, to be shortened
                return
            edit.saved = saved
        edit.field.set_value(edit.saved)


@dataclass(frozen=True, slots=True)
class RunFields:
    title: TitleField
    user_notes: UserNotesField

    def leave(self) -> None:
        """Keep what is typed into a recording when another one is shown."""
        self.title.leave()
        self.user_notes.leave()
