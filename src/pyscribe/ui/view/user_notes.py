from dataclasses import dataclass

from nicegui import ui

from pyscribe.ui.control.views import RunView
from pyscribe.ui.view.edits import FieldEdit
from pyscribe.ui.view.title import TitleField
from pyscribe.ui.view.window import Window

PLACEHOLDER = "Your own notes, or a chat from the meeting pasted here"
USED = "The summary takes your notes into account. They stay with this recording, not in the note."

LONGEST_PASTE = 300_000
"""More than is accepted, so that the app sees and refuses it with a message; the connection drops
a message of a million bytes, which this stays below at three bytes a letter."""


class UserNotesField:
    def __init__(self, w: Window) -> None:
        self._w = w
        self.edit: FieldEdit | None = None
        self._refused: dict[str, str] = {}

    def render(self, view: RunView) -> None:
        saved = view.notes.user_notes
        field = (
            ui.textarea(value=self._refused.get(view.id, saved), placeholder=PLACEHOLDER)
            .props(f'outlined maxlength={LONGEST_PASTE} aria-label="Your notes"')
            .classes("ps-user-notes w-full pt-3")
            .mark(f"user-notes:{view.id}")
        )
        edit = self.edit = FieldEdit(view.id, saved, field)
        field.on("focus", lambda: setattr(edit, "focused", True))
        field.on("blur", lambda: self.save(edit))
        ui.label(USED).classes("text-xs ps-muted pt-1")

    def busy(self) -> bool:
        return self.edit is not None and self.edit.busy()

    def leave(self) -> None:
        edit = self.edit
        if edit is not None and self._refused.get(edit.run_id) != str(edit.field.value or ""):
            self.save(edit)

    def not_shown(self) -> None:
        self.edit = None

    def save(self, edit: FieldEdit) -> None:
        edit.focused = False
        typed = str(edit.field.value or "")
        saved = (
            edit.saved
            if typed.strip() == edit.saved
            else self._w.feedback.guard(
                lambda: self._w.c.actions.set_user_notes(edit.run_id, typed)
            )
        )
        if saved is None:  # the text stays, to be shortened or saved once the disk has room
            self._refused[edit.run_id] = typed
            return
        self._refused.pop(edit.run_id, None)
        edit.saved = saved
        edit.field.set_value(saved)


@dataclass(frozen=True, slots=True)
class RunFields:
    title: TitleField
    user_notes: UserNotesField

    def leave(self) -> None:
        """Keep what is typed into a recording when another one is shown."""
        self.title.leave()
        self.user_notes.leave()
