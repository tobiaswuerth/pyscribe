from collections.abc import Iterator
from contextlib import contextmanager

from nicegui import ui

from pyscribe.ui.view.elements import help_tip


@contextmanager
def stage(number: int, name: str, *, tip: str = "", last: bool = False) -> Iterator[None]:
    with ui.element("div").classes("ps-stage-rail"):
        ui.label(str(number)).classes("ps-stage-number")
        if not last:
            ui.element("b")
    with ui.column().classes("min-w-0 gap-0 pb-8"):
        with ui.element("div").classes("ps-stage-name").mark("stage-name"):
            ui.label(name)
            if tip:
                help_tip(tip, f"About {name}")
        with ui.column().classes("ps-group w-full gap-0"):
            yield


@contextmanager
def setting(label: str, *, sub: str = "", tip: str = "") -> Iterator[None]:
    with ui.element("div").classes("ps-setting w-full"):
        with ui.element("div").classes("flex-1 min-w-0"):
            with ui.row().classes("items-center gap-1.5 no-wrap"):
                ui.label(label)
                if tip:
                    help_tip(tip, f"About {label}")
            if sub:
                ui.label(sub).classes("ps-setting-sub")
        yield
