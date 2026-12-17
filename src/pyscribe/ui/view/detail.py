from nicegui import ui

from pyscribe.ui.control.views import RunView, Setup
from pyscribe.ui.view.bulk import BulkView
from pyscribe.ui.view.elements import icon_button, menu
from pyscribe.ui.view.run_menu import RunMenu
from pyscribe.ui.view.run_page import AutomaticSummary, RunPage, Shown, automatic_summary
from pyscribe.ui.view.step_actions import StepActions
from pyscribe.ui.view.user_notes import RunFields
from pyscribe.ui.view.window import Window


def welcome(setup: Setup) -> None:
    with ui.column().classes("w-full items-center text-center gap-2 pt-24"):
        ui.icon("graphic_eq").classes("text-5xl ps-muted")
        ui.label("Ready to record").classes("text-[15px] font-semibold")
        ui.label(
            "Choose the inputs in the Recorder on the right, then press Record. "
            "A recording moves through its steps on its own once it stops."
        ).classes("ps-muted max-w-md")
        if not setup.model_ready:
            ui.label(
                f"{setup.model.label} downloads with the first transcription "
                f"(about {setup.model.download_gb:.1f} GB)."
            ).classes("text-xs ps-muted").mark("model-download")


class Detail:
    def __init__(
        self,
        w: Window,
        fields: RunFields,
        actions: StepActions,
        bulk: BulkView,
        run_menu: RunMenu,
    ) -> None:
        self._w = w
        self._title = fields.title
        self._bulk = bulk
        self._menu = run_menu
        self._automatic_shown: AutomaticSummary | None = None
        self._drawn: str | None = None
        self.run = RunPage(w, actions, fields.user_notes)

    @ui.refreshable_method
    def render(self) -> None:
        self._drawn = None
        self._automatic_shown = None
        state = self._w.state
        if state.several():
            self._bulk.render()
            return
        view = state.shown
        if view is None:
            welcome(self._w.c.speakers.setup())
            return
        self._drawn = view.id
        self.run.render(self._gather(view))

    def redraw(self) -> None:
        view = self._w.state.shown
        if self._w.state.several() or view is None or view.id != self._drawn:
            _ = self.render.refresh()
        else:
            self.run.update(self._gather(view))

    def _gather(self, view: RunView) -> Shown:
        automatic = self._automatic_shown = automatic_summary(self._w.c.automatic, view)
        details = (
            self._w.feedback.guard(lambda: self._w.c.runs.details(view.id)) if view.info else None
        )
        return Shown(view, details, automatic, self._w.summarizing(view.id))

    def heading(self) -> None:
        with ui.row().classes("items-start no-wrap w-full gap-2"):
            with ui.column().classes("flex-1 min-w-0 gap-0"):
                self._title.render()
            self.more()

    @ui.refreshable_method
    def more(self) -> None:
        view = self._w.state.shown
        if view is None or view.recording is not None or self._w.state.several():
            return
        with icon_button("more_horiz", "More").mark(f"more:{view.id}"), menu():
            self._menu.items(view)

    def read_selected(self) -> RunView | None:
        selected = self._w.state.selected
        if selected is None:
            return None
        return self._w.feedback.guard(lambda: self._w.c.runs.view(selected))

    def show_run(self, *, force: bool = False) -> None:
        # A title field in use keeps its text and focus.
        state = self._w.state
        view = self.read_selected()
        # The automatic summary (why it failed, whether it is being written) is no part of the
        # view, so it is compared on its own.
        unchanged = (
            view is not None
            and view == state.shown
            and automatic_summary(self._w.c.automatic, view) == self._automatic_shown
        )
        if unchanged and not force and not state.several():
            return
        state.shown = view
        edit = self._title.edit
        if not (edit and view and edit.run_id == view.id and edit.busy()):
            _ = self._title.render.refresh()
        _ = self.more.refresh()
        self.redraw()
