from collections.abc import Callable
from functools import partial

from nicegui import ui

from pyscribe.ui.control.runs import MISSING_TRANSCRIPT
from pyscribe.ui.control.views import RunDetails, RunView
from pyscribe.ui.formatting import transcript_html
from pyscribe.ui.view.elements import operable


class NoteTabs:
    """The summary and the transcript one at a time: once there is a summary, it is read first."""

    def __init__(self, redraw: Callable[[], object]) -> None:
        self._redraw = redraw
        self.tab = "summary"

    def render(self, view: RunView, details: RunDetails | None) -> None:
        summary = view.notes.summary
        shown = self.tab if summary is not None else "transcript"
        with ui.element("div").classes("ps-tabs mt-7").props("role=tablist"):
            for key, label in (("summary", "Summary"), ("transcript", "Transcript")):
                if key == "summary" and summary is None:
                    continue
                tab = ui.label(label).classes("ps-tab" + (" on" if key == shown else ""))
                operable(tab, partial(self.choose, key), role="tab")
                tab.props(f"aria-selected={str(key == shown).lower()}").mark(f"tab-{key}")
        if shown == "summary" and summary is not None:
            ui.markdown(summary.markdown).classes("summary w-full pt-2").mark(f"summary:{view.id}")
        elif details is None or details.transcript is None:
            ui.label(MISSING_TRANSCRIPT).classes("text-xs ps-error pt-3")
        else:
            ui.html(transcript_html(details.transcript)).classes("transcript w-full").mark(
                f"text:{view.id}"
            )

    def choose(self, tab: str) -> None:
        self.tab = tab
        self._redraw()
