from collections.abc import Callable, Sequence
from typing import Literal

from nicegui import ui
from nicegui.events import GenericEventArguments

Action = Callable[[GenericEventArguments], object] | Callable[[], object]
Look = Literal["quiet", "filled", "busy", "danger"]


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
        .classes("w-full gap-0.5 no-wrap")
        .props(f'role=listbox aria-multiselectable=true aria-label="{name}"')
    )


def text_button(
    label: str, on_click: Callable[[], object] | None = None, *, look: Look = "quiet"
) -> ui.button:
    return (
        ui.button(label, on_click=on_click, color=None)
        .props("unelevated no-caps")
        .classes(f"ps-btn ps-{look}")
    )


def icon_button(icon: str, label: str, on_click: Callable[[], object] | None = None) -> ui.button:
    button = ui.button(icon=icon, on_click=on_click, color=None)
    button.props(f'flat dense aria-label="{label}"').classes("ps-icon").tooltip(label)
    return button


def help_tip(text: str, about: str) -> ui.icon:
    tip = ui.icon("help_outline").classes("ps-help").props(f'tabindex=0 aria-label="{about}"')
    with tip:
        ui.tooltip(text)
    return tip


def menu() -> ui.menu:
    return ui.menu().classes("ps-menu")


def menu_label(text: str) -> None:
    ui.label(text).classes("ps-label")
