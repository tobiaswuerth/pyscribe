from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from nicegui import ui

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.ui.control.automation import Automation
from pyscribe.ui.control.runs import MISSING_TRANSCRIPT
from pyscribe.ui.control.views import RunDetails, RunView, Setup
from pyscribe.ui.formatting import (
    count_label,
    format_bytes,
    format_created,
    stage_text,
    status_kind,
    transcript_html,
)
from pyscribe.ui.playback import PLAYBACK_PATH
from pyscribe.ui.view.bulk import BulkView
from pyscribe.ui.view.describe import credited, meta
from pyscribe.ui.view.elements import stat
from pyscribe.ui.view.lanes import RecordingLanes
from pyscribe.ui.view.run_buttons import RunButtons
from pyscribe.ui.view.title import TitleField
from pyscribe.ui.view.window import Window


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
        ui.icon("graphic_eq").classes("text-6xl ps-muted")
        ui.label("Ready to record").classes("text-xl font-semibold")
        ui.label(
            "Tick the microphones and speakers to record in the panel on the right (the speaker"
            " icon in the header opens it in a narrow window), then press Record. "
            "Recordings are transcribed when you stop."
        ).classes("ps-muted max-w-md")
        if not setup.model_ready:
            ui.label(
                f"{setup.model.label} downloads with the first transcription "
                f"(about {setup.model.download_gb:.1f} GB)."
            ).classes("text-sm ps-muted").mark("model-download")


def heading(view: RunView, details: RunDetails | None) -> None:
    with ui.column().classes("w-full gap-1"):
        ui.label(meta(view)).classes("text-sm ps-muted")
        with ui.row().classes("gap-2 pt-1"):
            # The state alone: the line under the title follows the stage of a running job.
            kind = status_kind(view.info, view.status, recording=view.recording)
            stat("radio_button_checked", kind.capitalize())
            if details is not None and details.transcript is not None:
                stat("notes", count_label(details.words, "word"))
                stat("group", count_label(details.speakers, "speaker"))
            if (
                details is not None
                and view.info is not None
                and not view.info.audio_deleted
                and view.recording is None  # the size of a growing file would be stale
            ):
                stat("save", format_bytes(details.audio_bytes))


def player(view: RunView, details: RunDetails | None) -> None:
    if view.recording is None and view.has_audio and details is not None and details.audio_bytes:
        ui.audio(PLAYBACK_PATH.format(run_id=view.id)).props("preload=none").classes("w-full").mark(
            f"player:{view.id}"
        )


def summary_card(view: RunView, copy: Callable[[str, str], Awaitable[None]]) -> None:
    summary = view.notes.summary
    if summary is None:
        return
    with ui.column().classes("ps-card w-full p-4 gap-1").mark(f"summary:{view.id}"):
        with ui.row().classes("items-center w-full no-wrap"):
            # The model's own sections ('Summary', 'Decisions', ...) follow, so no second one.
            ui.label("Notes").classes("ps-section")
            model = credited(summary.model)
            ui.label(f"{model} · {format_created(summary.created)}").classes(
                "text-xs ps-muted ml-2"
            )
            ui.space()
            ui.button(
                icon="content_copy",
                on_click=lambda: copy(summary.markdown, "Summary"),
            ).props('outline round dense size=sm aria-label="Copy the summary"').mark(
                f"copy-summary:{view.id}"
            ).tooltip("Copy the summary")
        ui.markdown(summary.markdown).classes("summary w-full")


def transcript_section(run_id: str, details: RunDetails | None) -> None:
    with ui.column().classes("w-full gap-2 pt-2"):
        ui.label("Transcript").classes("ps-section")
        if details is None or details.transcript is None:
            ui.label(MISSING_TRANSCRIPT).classes("text-sm ps-error")
            return
        ui.html(transcript_html(details.transcript)).classes("transcript w-full").mark(
            f"text:{run_id}"
        )


class Detail:
    def __init__(
        self,
        w: Window,
        title: TitleField,
        buttons: RunButtons,
        bulk: BulkView,
        copy: Callable[[str, str], Awaitable[None]],
    ) -> None:
        self._w = w
        self._title = title
        self._buttons = buttons
        self._bulk = bulk
        self._copy = copy
        self._progress: tuple[str, ui.linear_progress, ui.label] | None = None
        self._automatic_shown: AutomaticSummary | None = None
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
        heading(view, details)
        self._buttons.row(view, details, summarizing=automatic.summarizing)
        if view.recording is not None:
            self.lanes.render()
        player(view, details)
        status = view.status
        job = status.state if status else None
        if status is not None and job is JobState.RUNNING:
            with ui.column().classes("w-full gap-1"):
                bar = ui.linear_progress(value=status.progress, show_value=False, size="6px")
                stage = ui.label(stage_text(status)).classes("text-xs ps-muted")
            self._progress = (view.id, bar.props("rounded"), stage)
        if status is not None and status.error and job is JobState.FAILED:
            ui.label(status.error).classes("text-sm ps-error whitespace-pre-wrap").mark(
                f"error:{view.id}"
            )
        if view.problem:
            ui.label(view.problem).classes("text-sm ps-error")
        if automatic.problem:
            ui.label(f"The automatic summary failed: {automatic.problem}").classes(
                "text-sm ps-error whitespace-pre-wrap"
            ).mark(f"summary-problem:{view.id}")
        summary_card(view, self._copy)
        if job is JobState.DONE or (details is not None and details.transcript is not None):
            transcript_section(view.id, details)

    def update_progress(self, statuses: dict[str, JobStatus]) -> None:
        if self._progress is not None:
            run_id, bar, stage = self._progress
            current = statuses.get(run_id)
            if current is not None:
                bar.set_value(current.progress)
                stage.set_text(stage_text(current))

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
        _ = self.render.refresh()
