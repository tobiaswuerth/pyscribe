from collections.abc import Callable, Sequence

from nicegui import ui
from nicegui.events import GenericEventArguments

Action = Callable[[GenericEventArguments], object] | Callable[[], object]


def operable(
    element: ui.element,
    action: Action,
    *,
    role: str,
    keys: Sequence[str] | None = None,
) -> None:
    element.props(f"role={role} tabindex=0")
    element.on("click", action, args=keys)
    element.on("keydown.enter", action, args=keys)
    element.on("keydown.space.prevent", action, args=keys)


def mark_selected(item: ui.element, *, selected: bool) -> None:
    if selected:
        item.classes(add="selected")
    else:
        item.classes(remove="selected")
    item.props(f"aria-selected={str(selected).lower()}")


def listbox(name: str) -> ui.column:
    return (
        ui.column()
        .classes("w-full gap-1 no-wrap")
        .props(f'role=listbox aria-multiselectable=true aria-label="{name}"')
    )


def stat(icon: str, text: str) -> None:
    with ui.element("span").classes("stat"):
        ui.icon(icon).classes("text-sm")
        ui.label(text)
