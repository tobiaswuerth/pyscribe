from dataclasses import dataclass
from functools import partial

from nicegui import ui

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.transcription import PRESETS
from pyscribe.ui.control.automation import Automation
from pyscribe.ui.control.stages import stage_states
from pyscribe.ui.control.views import RunDetails, RunView, Setup
from pyscribe.ui.formatting import format_bytes, stage_text
from pyscribe.ui.view.bulk import BulkCommands, BulkView
from pyscribe.ui.view.describe import credited, short_date, sources
from pyscribe.ui.view.elements import icon_button, menu
from pyscribe.ui.view.lanes import RecordingLanes
from pyscribe.ui.view.player import Player
from pyscribe.ui.view.process import steps
from pyscribe.ui.view.step_actions import StepActions
from pyscribe.ui.view.step_text import Moment, running_detail, step_texts
from pyscribe.ui.view.tabs import NoteTabs
from pyscribe.ui.view.title import TitleField
from pyscribe.ui.view.window import Window

_MODEL_NAMES = {p.id: p.label.split(" - ", 1)[-1] for p in PRESETS}


@dataclass(frozen=True, slots=True)
class AutomaticSummary:
    problem: str | None
    summarizing: bool


def automatic_summary(automatic: Automation, view: RunView) -> AutomaticSummary:
    return AutomaticSummary(
        automatic.problem(view.id, view.notes.summary), automatic.summarizing == view.id
    )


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


def meta(view: RunView, details: RunDetails | None, *, year: int) -> None:
    info = view.info
    with ui.element("div").classes("ps-meta pt-1").mark(f"meta:{view.id}"):
        if info is not None and not view.title_is_date:
            ui.label(short_date(info.created, year=year))
        if info is not None and info.tracks:
            with ui.element("span"):
                ui.icon("mic").classes("text-sm")
                ui.label(sources(info))
        transcript = details.transcript if details is not None else None
        if transcript is not None:
            with ui.element("span").tooltip("Transcribed with"):
                ui.icon("subtitles").classes("text-sm")
                ui.label(_MODEL_NAMES.get(transcript.model, transcript.model))
        if view.notes.summary is not None:
            with ui.element("span").tooltip("Summarized with"):
                ui.icon("auto_awesome").classes("text-sm")
                ui.label(credited(view.notes.summary.model))
        if (
            details is not None
            and view.has_audio
            and view.recording is None
            and details.audio_bytes
        ):
            ui.label(format_bytes(details.audio_bytes))


def hints(view: RunView, automatic: AutomaticSummary, *, auto_transcribe: bool) -> None:
    job = view.status.state if view.status is not None else None
    hint = ""
    if view.recording is not None and auto_transcribe:
        hint = "Transcription starts on its own when you stop the recording."
    elif job in {JobState.QUEUED, JobState.RUNNING}:
        hint = "The transcript appears here when the transcription is done."
    if hint:
        ui.label(hint).classes("text-xs ps-muted pt-2.5")
    if view.problem:
        ui.label(view.problem).classes("text-xs ps-error pt-2.5")
    if automatic.problem:
        ui.label(f"The automatic summary failed: {automatic.problem}").classes(
            "text-xs ps-error whitespace-pre-wrap pt-2.5"
        ).mark(f"summary-problem:{view.id}")


class Detail:
    def __init__(
        self,
        w: Window,
        title: TitleField,
        actions: StepActions,
        bulk: BulkView,
        archive: BulkCommands,
    ) -> None:
        self._w = w
        self._title = title
        self._actions = actions
        self._bulk = bulk
        self._archive = archive
        self._progress: tuple[str, ui.element, ui.label] | None = None
        self._automatic_shown: AutomaticSummary | None = None
        self.tabs = NoteTabs(self.render.refresh)
        self.lanes = RecordingLanes(w)

    @ui.refreshable_method
    def render(self) -> None:
        self._progress = None
        self._automatic_shown = None
        self.lanes = RecordingLanes(self._w)
        state = self._w.state
        if state.several():
            self._bulk.render()
            return
        view = state.shown
        if view is None:
            welcome(self._w.c.speakers.setup())
            return
        automatic = self._automatic_shown = automatic_summary(self._w.c.automatic, view)
        details = (
            self._w.feedback.guard(lambda: self._w.c.runs.details(view.id)) if view.info else None
        )
        meta(view, details, year=self._w.c.now().year)
        self.card(view, details, summarizing=automatic.summarizing or view.id in state.summarizing)
        hints(view, automatic, auto_transcribe=self._w.c.settings.transcription.auto_transcribe)
        job = view.status.state if view.status is not None else None
        transcript = details is not None and details.transcript is not None
        # A finished job whose transcript is gone still shows its tab, which says so.
        if transcript or job is JobState.DONE or view.notes.summary is not None:
            self.tabs.render(view, details)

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
        c, confirm = self._w.c, self._w.confirm
        run_id, title = view.id, view.title
        with icon_button("more_horiz", "More").mark(f"more:{run_id}"), menu():
            ui.menu_item(
                "Show in folder",
                lambda: self._w.feedback.guard(
                    lambda: self._w.dialogs.show_folder(c.runs.run_dir(run_id))
                ),
            ).mark(f"show-folder:{run_id}")
            ui.menu_item(
                "Unarchive" if view.archived else "Archive",
                lambda: self._archive.archive([run_id], archived=not view.archived),
            ).mark(f"archive:{run_id}")
            ui.separator()
            ui.menu_item(
                "Delete recording…",
                lambda: confirm.ask(
                    f"Delete the recording '{title}' with its audio and transcript? "
                    "This cannot be undone.",
                    lambda: c.actions.delete_run(run_id),
                ),
            ).classes("ps-error").mark(f"delete:{run_id}")

    def card(self, view: RunView, details: RunDetails | None, *, summarizing: bool) -> None:
        states = stage_states(view, summarizing=summarizing)
        c = self._w.c
        recorded = c.recording.status().elapsed_s if view.recording is not None else 0.0
        texts = step_texts(view, states, details, c.settings, Moment(c.now(), recorded))
        failed = states[1] == "failed"
        card = ui.column().classes("ps-card w-full gap-0 mt-5 overflow-hidden")
        if failed:
            card.style("border-color: var(--ps-rec)")
        with card:
            steps(view, states, texts, self._actions, partial(self.bar, view.id))
            if failed and view.status is not None and view.status.error:
                with ui.column().classes("w-full gap-1 px-5 py-3 border-t border-[var(--ps-line)]"):
                    ui.label("Transcription failed.").classes("text-[13px] font-semibold ps-error")
                    ui.label(view.status.error).classes(
                        "text-xs ps-muted whitespace-pre-wrap"
                    ).mark(f"error:{view.id}")
            if view.recording is not None:
                self.lanes.render()
            elif (
                view.has_audio
                and view.info is not None
                and details is not None
                and details.audio_bytes
            ):
                with ui.element("div").classes("w-full px-4 py-3 border-t border-[var(--ps-line)]"):
                    Player(self._w, view.id, view.info.duration_s).render()

    def bar(self, run_id: str, status: JobStatus, shown: ui.label) -> None:
        with ui.element("div").classes("ps-progress"):
            fill = ui.element("div").style(f"width: {status.progress * 100:.1f}%")
        shown.tooltip(stage_text(status))
        self._progress = (run_id, fill.mark(f"progress:{run_id}"), shown.mark(f"stage:{run_id}"))

    def update_progress(self, statuses: dict[str, JobStatus]) -> None:
        if self._progress is not None:
            run_id, fill, shown = self._progress
            current = statuses.get(run_id)
            if current is not None:
                fill.style(f"width: {current.progress * 100:.1f}%")
                shown.set_text(running_detail(current))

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
        _ = self.render.refresh()
