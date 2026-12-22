from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Literal

from nicegui import ui
from nicegui.events import GenericEventArguments

from pyscribe.ui.view.describe import folder_labels

Action = Callable[[GenericEventArguments], object] | Callable[[], object]
RECORDINGS_ICON = "sym_o_dock_to_left"
RECORDER_ICON = "sym_o_dock_to_right"
"""A window with its side panel marked, as browsers and editors show their panel toggles."""
Look = Literal["quiet", "filled", "busy", "destroy", "remove", "include", "exclude"]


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


def menu(opener: ui.element) -> ui.menu:
    opener.props("aria-haspopup=menu")
    with opener:
        return ui.menu().classes("ps-menu")


def menu_label(text: str) -> None:
    ui.label(text).classes("ps-label")


def menu_entry(
    text: str, action: Callable[[], object], marker: str, side: str = ""
) -> ui.menu_item:
    with (
        ui.menu_item(on_click=action).mark(marker) as item,
        ui.row().classes("items-center w-full no-wrap gap-4"),
    ):
        ui.label(text)
        if side:
            ui.space()
            ui.label(side).classes("text-xs ps-muted pl-4")
    return item


def folder_items(
    folders: Sequence[Path],
    save: Callable[[Path], object],
    elsewhere: Callable[[], object],
    *,
    marker: str,
    other_marker: str,
) -> None:
    for number, (folder, label) in enumerate(zip(folders, folder_labels(folders), strict=True)):
        numbered = marker if number == 0 else f"{marker}:{number}"
        side = "last used" if number == 0 else ""
        menu_entry(label, partial(save, folder), numbered, side).tooltip(str(folder))
    menu_entry("Other folder…" if folders else "Choose a folder…", elsewhere, other_marker)
