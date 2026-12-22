from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from nicegui import ui

from pyscribe.domain.jobs import JobState
from pyscribe.ui.control.runs import MISSING_TRANSCRIPT
from pyscribe.ui.control.views import RunDetails, RunView
from pyscribe.ui.formatting import transcript_html
from pyscribe.ui.view.elements import operable
from pyscribe.ui.view.user_notes import UserNotesField

if TYPE_CHECKING:
    from datetime import datetime

EMPTY_TRANSCRIPT = "The transcript is empty: no speech was recognized."
TABS = {"summary": "Summary", "transcript": "Transcript", "notes": "Notes"}


def _present(view: RunView, details: RunDetails | None) -> list[str]:
    summary = view.notes.summary is not None
    job = view.status.state if view.status is not None else None
    transcribed = details is not None and details.transcript is not None
    # A finished job whose transcript is gone still shows its tab, which says so.
    present = {
        "summary": summary,
        "transcript": transcribed or job is JobState.DONE or summary,
        "notes": True,
    }
    return [key for key in TABS if present[key]]


def _formatted(markdown: str) -> ui.element:
    try:
        return ui.markdown(markdown).classes("summary w-full pt-2")
    except RecursionError:  # lists or quotes nested over a hundred deep
        return ui.label(markdown).classes("whitespace-pre-wrap break-words w-full pt-2")


class NoteTabs:
    """Summary, transcript and notes one at a time; the tab chosen stays for the next recording."""

    def __init__(self, redraw: Callable[[], object], user_notes: UserNotesField) -> None:
        self._redraw = redraw
        self._user_notes = user_notes
        self.tab = "summary"
        self._last: tuple[str, datetime | None] | None = None

    def render(self, view: RunView, details: RunDetails | None) -> None:
        self._show_a_new_summary(view)
        summary = view.notes.summary
        present = _present(view, details)
        shown = self.tab if self.tab in present else present[0]
        with ui.element("div").classes("ps-tabs mt-7").props("role=tablist"):
            for key in present:
                tab = ui.label(TABS[key]).classes("ps-tab" + (" on" if key == shown else ""))
                operable(tab, partial(self.choose, key), role="tab")
                tab.props(f"aria-selected={str(key == shown).lower()}").mark(f"tab-{key}")
        if shown == "notes":
            self._user_notes.render(view)
            return
        self._user_notes.not_shown()
        if shown == "summary" and summary is not None:
            _formatted(summary.markdown).mark(f"summary:{view.id}")
        elif details is None or details.transcript is None:
            ui.label(MISSING_TRANSCRIPT).classes("text-xs ps-error pt-3")
        elif not details.transcript.utterances:
            ui.label(EMPTY_TRANSCRIPT).classes("text-sm italic ps-muted pt-3")
        else:
            ui.html(transcript_html(details.transcript)).classes("transcript w-full").mark(
                f"text:{view.id}"
            )

    def _show_a_new_summary(self, view: RunView) -> None:
        summary = view.notes.summary
        written = (view.id, summary.created if summary is not None else None)
        if self._last is not None and self._last[0] == view.id and self._last != written:
            self.tab = "summary"
        self._last = written

    def choose(self, tab: str) -> None:
        self.tab = tab
        self._redraw()
