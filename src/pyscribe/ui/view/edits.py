from dataclasses import dataclass

from nicegui import ui


@dataclass(slots=True)
class FieldEdit:
    run_id: str
    saved: str
    field: ui.input
    focused: bool = False

    def busy(self) -> bool:
        return self.focused or str(self.field.value or "") != self.saved
