"""The PyScribe window.

Recording controls on top, recordings on the left, the selected recording in the middle,
microphones and speakers on the right.
"""

import asyncio
import logging
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

from nicegui import run, ui
from nicegui.events import ValueChangeEventArguments
from pydantic import ValidationError

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import SUMMARY_MODELS, TITLE_MAX, clean_title
from pyscribe.domain.transcript import format_duration
from pyscribe.domain.transcription import LANGUAGES, ComputeDevice, preset
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.engine.hub import SIGNUP_URL, TERMS_URL, TOKENS_URL, HubError
from pyscribe.jobs.protocol import DEFAULT_PORT
from pyscribe.jobs.remote import RemoteError
from pyscribe.storage.runs import RunStoreError
from pyscribe.storage.settings import Backend, SettingsError
from pyscribe.summary.claude_cli import SummaryError
from pyscribe.ui.controller import MISSING_TRANSCRIPT, AppController, RunDetails, RunView, Saved
from pyscribe.ui.formatting import (
    count_label,
    format_bytes,
    format_created,
    running_text,
    stage_text,
    status_text,
    transcript_html,
)
from pyscribe.ui.ports import Clipboard, Dialogs
from pyscribe.ui.theme import CSS, badge_class

logger = logging.getLogger(__name__)
TICK_S = 0.2
LTR_MARK = "\u200e"
LEFT_DRAWER_FROM_PX = 1100
RIGHT_DRAWER_FROM_PX = 700
"""Window widths from which a drawer sits beside the middle; below, its header icon opens it."""
PAGE_SIZE = 12
"""Recordings listed before 'Show older'."""
USER_ERRORS = (
    ValueError,
    OSError,
    InvalidTransitionError,
    RemoteError,
    AudioDecodeError,
    SettingsError,
    RunStoreError,
    ValidationError,
    SummaryError,
    HubError,
)
BACKEND_LABELS: dict[Backend, str] = {"local": "This PC", "remote": "Remote worker"}
DEVICE_LABELS = {ComputeDevice.CUDA: "Graphics card (GPU)", ComputeDevice.CPU: "Processor (CPU)"}
MODEL_NAMES: dict[str, str] = dict(SUMMARY_MODELS.items())
LOST_HELP = (
    "This device stopped delivering audio (unplugged, disabled, or reset by a call app). "
    "PyScribe opens it again every few seconds and continues its track once audio arrives; "
    "until then the track records silence, so everything stays aligned."
)
NO_DEVICES = (
    "No devices found. Check that the device is connected; on macOS allow PyScribe under "
    "Privacy & Security, Microphone and System Audio Recording."
)
LISTING_FAILED = "The recordings could not be listed. Check the folder, then press Reload."
UNSAVED_WORKER = "The worker URL and token are not saved yet. Open Settings and press Save."
Kind = Literal["positive", "negative", "warning", "info"]


@dataclass(slots=True)
class TitleEdit:
    """The title field of the shown recording, and whether the user is in the middle of it."""

    run_id: str
    saved: str
    field: ui.input
    focused: bool = False

    def busy(self) -> bool:
        return self.focused or str(self.field.value or "") != self.saved


class Page:
    def __init__(self, controller: AppController, dialogs: Dialogs, clipboard: Clipboard) -> None:
        self.c = controller
        self.dialogs = dialogs
        self.clipboard = clipboard
        self.levels: dict[str, ui.linear_progress] = {}
        self.progress: tuple[str, ui.linear_progress, ui.label] | None = None
        self.selected: str | None = None
        self.shown: RunView | None = None
        self.views: list[RunView] = []
        self.listing_failed = False
        self.items: dict[str, ui.element] = {}
        self.rows: dict[str, ui.element] = {}
        self.badges: dict[str, ui.badge] = {}
        self.replacing_token = False
        """The user asked to replace the stored Hugging Face token."""
        self.title: TitleEdit | None = None
        self.shown_count = PAGE_SIZE
        self.query = ""
        self.summarizing: set[str] = set()
        self.remote_pending = False
        """The user chose the remote worker but has not saved its URL yet."""
        self.remote_draft: tuple[str, str] | None = None
        """URL and token as typed, until they are saved."""
        self.reading = 0
        """Folder reads in flight; the window shows the older state until they are done."""
        self._reloads = 0
        self._recorder_key: tuple[object, ...] = ()
        self._jobs_key: tuple[object, ...] = ()
        self._lost_reported: frozenset[str] = frozenset()
        self._reasons_reported: dict[str, str] = {}
        self._error_reported: str | None = None
        self._silent_reported: frozenset[str] = frozenset()
        self._notice_reported: str | None = None
        self._missing_hidden: tuple[str, ...] = ()
        """The missing devices whose hint the user closed; it shows again once that changes."""
        self._confirmed: Callable[[], None] | None = None
        self._busy = asyncio.Lock()
        """Held while a slow recorder call runs off the event loop; the buttons wait for it."""

    # Layout ------------------------------------------------------------------------------------

    async def render(self) -> None:
        ui.add_css(CSS)
        self.client = ui.context.client
        self.show_list(await self.read_runs())
        self.selected = self.views[0].id if self.views else None
        self.shown = self.read_selected()
        with (
            ui.left_drawer(bordered=True)
            .props(f"width=320 breakpoint={LEFT_DRAWER_FROM_PX}")
            .classes("ps-drawer") as self.left
        ):
            self.recordings()
        with (
            ui.right_drawer(bordered=True)
            .props(f"width=300 breakpoint={RIGHT_DRAWER_FROM_PX}")
            .classes("ps-drawer") as self.right
        ):
            self.sources()
        with ui.header().classes("ps-header items-center gap-2 px-3 py-2"):
            ui.button(icon="menu", on_click=self.left.toggle).props(
                'flat round dense aria-label="Show or hide the recordings"'
            ).tooltip("Recordings")
            ui.label("PyScribe").classes("text-lg font-semibold tracking-tight mr-4")
            self.controls()
            self.clock = (
                ui.label(self.clock_text(self.c.recorder_status()))
                .classes("clock text-base ml-2")
                .mark("clock")
            )
            ui.space()
            self.setup_chip()
            ui.button(icon="tune", on_click=self.open_settings).props(
                'flat round aria-label="Settings"'
            ).mark("settings").tooltip("Settings")
            ui.button(icon="graphic_eq", on_click=self.right.toggle).props(
                'flat round dense aria-label="Show or hide the microphones and speakers"'
            ).tooltip("Microphones and speakers")
        with ui.column().classes("w-full max-w-5xl mx-auto px-6 py-5 gap-4") as self.main:
            self.title_field()
            self.detail()
        self.settings_dialog()
        self.confirmation()
        if self.c.device_error:
            self.notify(self.device_problem(), kind="negative", timeout=0, close_button="OK")
        self._recorder_key = self.recorder_key(self.c.recorder_status())
        self._jobs_key = self.jobs_key(self.c.job_statuses())
        ui.timer(TICK_S, self.tick)

    def controls(self) -> None:
        self.record_button = ui.button("Record", icon="fiber_manual_record", on_click=self.start)
        self.record_button.props("color=negative unelevated rounded no-caps").mark("start")
        self.pause_button = ui.button("Pause", icon="pause", on_click=self.pause_or_resume)
        self.pause_button.props("outline rounded no-caps").mark("pause")
        self.stop_button = ui.button("Stop", icon="stop", on_click=self.stop)
        self.stop_button.props("outline rounded no-caps").mark("stop")
        self.update_controls()

    def update_controls(self) -> None:
        """Show what the recorder allows; the buttons stay the same elements, so focus stays."""
        state = self.c.recorder_status().state
        idle = state is RecorderState.IDLE
        free = not self._busy.locked()
        self.record_button.set_enabled(free and idle and bool(self.c.recordable_devices()))
        paused = state is RecorderState.PAUSED
        self.pause_button.set_text("Resume" if paused else "Pause")
        self.pause_button.props(f"icon={'play_arrow' if paused else 'pause'}")
        self.pause_button.set_enabled(free and not idle)
        self.stop_button.set_enabled(free and not idle)

    @ui.refreshable_method
    def setup_chip(self) -> None:
        if not self.c.setup().speakers_ready:
            ui.button(
                "Setup needed", icon="warning", color=None, on_click=self.open_settings
            ).props("flat no-caps").classes("ps-warning").mark("setup-needed").tooltip(
                "Speaker separation needs a Hugging Face token"
            )

    # Recordings (left) -------------------------------------------------------------------------

    def recordings(self) -> None:
        with ui.column().classes("w-full h-full gap-2 no-wrap"):
            with ui.row().classes("items-center w-full no-wrap"):
                ui.label("Recordings").classes("ps-section")
                ui.space()
                ui.button(icon="refresh", on_click=self.refresh_runs).props(
                    'flat round dense size=sm aria-label="Reload the folder"'
                ).mark("refresh-runs").tooltip("Reload the folder")
                ui.button(icon="upload_file", on_click=self.add_file).props(
                    'flat round dense size=sm aria-label="Add an audio or video file"'
                ).mark("add-file").tooltip("Add an audio or video file")
            ui.input(
                placeholder="Search",
                value=self.query,
                on_change=lambda e: self.search(str(e.value or "")),
            ).props('dense outlined clearable debounce=250 aria-label="Search recordings"').classes(
                "w-full"
            ).mark("search")
            with ui.column().classes("w-full gap-1 grow overflow-auto no-wrap"):
                self.run_list()
            self.folder()

    @ui.refreshable_method
    def run_list(self) -> None:
        self.items.clear()
        self.badges.clear()
        if self.listing_failed:
            ui.label(LISTING_FAILED).classes("text-sm ps-error p-2")
            return
        if not self.views:
            ui.label("Nothing recorded yet. Pick devices on the right and press Record.").classes(
                "text-sm ps-muted p-2"
            )
            return
        needle = self.query.casefold()
        matches = [v for v in self.views if needle in self.searchable(v)]
        if not matches:
            ui.label("No recording matches.").classes("text-sm ps-muted p-2")
        for view in matches[: self.shown_count]:
            self.run_item(view)
        hidden = len(matches) - self.shown_count
        if hidden > 0:
            ui.button(f"Show {min(hidden, PAGE_SIZE)} older", on_click=self.show_more).props(
                "flat dense no-caps"
            ).classes("w-full").mark("show-more")

    def run_item(self, view: RunView) -> None:
        text = status_text(view.info, view.status, recording=view.recording)
        item = ui.element("div").classes("run-item").mark(f"run:{view.id}")
        self.operable(item, partial(self.select, view.id), role="button")
        self.mark_selected(item, selected=view.id == self.selected)
        self.items[view.id] = item
        with item, ui.row().classes("items-center no-wrap gap-2 w-full"):
            with ui.column().classes("gap-0 min-w-0 flex-1"):
                label = ui.label(view.title).classes("run-title ellipsis w-full")
                label.props["title"] = view.title  # the browser's own tip, for a cut-off title
                ui.label(self.when(view)).classes("text-xs ps-muted")
            self.badges[view.id] = (
                ui.badge(text, color=None)
                .props("rounded")
                .classes(badge_class(text.split()[0]))
                .mark(f"status:{view.id}")
            )

    @ui.refreshable_method
    def folder(self) -> None:
        with ui.row().classes("items-center w-full no-wrap gap-1 pt-2"):
            ui.icon("folder").classes("ps-muted")
            folder = str(self.c.save_dir)
            # rtl keeps the end of a long path visible; the marks keep its slashes and brackets
            # in place, which right-to-left text would move to the other end.
            ui.label(LTR_MARK + folder + LTR_MARK).classes(
                "text-xs ps-muted ellipsis min-w-0 flex-1"
            ).style("direction: rtl; text-align: left").tooltip(folder).mark("save-dir")
            ui.button("Change", on_click=self.browse).props("flat dense no-caps size=sm").mark(
                "browse"
            ).set_enabled(self.c.recorder_status().state is RecorderState.IDLE)

    # Sources (right) ---------------------------------------------------------------------------

    @ui.refreshable_method
    def sources(self) -> None:
        status = self.c.recorder_status()
        self.levels.clear()
        self.rows.clear()
        if self.c.device_error:
            ui.label(self.device_problem()).classes("text-sm ps-error").mark("device-error")
        missing = tuple(self.c.missing_devices())
        if missing != self._missing_hidden:
            self._missing_hidden = ()
        if missing and not self._missing_hidden:
            with ui.row().classes("items-center w-full no-wrap gap-1"):
                ui.label("Selected but not connected: " + ", ".join(missing)).classes(
                    "text-sm ps-muted flex-1 min-w-0"
                ).mark("missing-devices")
                ui.button(icon="close", on_click=partial(self.hide_missing, missing)).props(
                    'flat round dense size=xs aria-label="Hide this hint"'
                ).mark("hide-missing-devices").tooltip(
                    "Hide this hint; it shows again when another device goes missing"
                )
        for kind, title, icon in (
            (DeviceKind.INPUT, "Microphones", "mic"),
            (DeviceKind.OUTPUT, "Speakers (system audio)", "volume_up"),
        ):
            with ui.row().classes("items-center w-full no-wrap pt-2"):
                ui.label(title).classes("ps-section")
                ui.space()
                if kind is DeviceKind.INPUT:
                    ui.button(icon="refresh", on_click=self.refresh_devices).props(
                        'flat round dense size=sm aria-label="Look for new devices"'
                    ).mark("refresh-devices").tooltip("Look for new devices")
            devices = self.c.devices_of(kind)
            with ui.column().classes("w-full gap-1"):
                if not devices:
                    ui.label(NO_DEVICES).classes("text-sm ps-muted")
                for device in devices:
                    self.device_row(device, status, icon)

    def hide_missing(self, missing: tuple[str, ...]) -> None:
        self._missing_hidden = missing
        self.sources.refresh()

    def device_problem(self) -> str:
        return f"The audio devices could not be listed: {self.c.device_error}"

    def device_row(self, device: AudioDevice, status: RecorderStatus, icon: str) -> None:
        live = device.id in status.devices
        lost = device.id in status.lost
        paused = status.state is RecorderState.PAUSED
        chosen = device.id in self.c.selected
        classes = ["device-row"] + (["selected"] if chosen else [])
        if live:
            classes += ["lost"] if lost else ["paused"] if paused else ["recording"]
        row = ui.element("div").classes(" ".join(classes)).mark(device_marker(device.id))
        self.operable(row, partial(self.toggle, device.id), role="checkbox")
        row.props(f"aria-checked={str(chosen).lower()}")
        self.rows[device.id] = row
        with row:
            with ui.row().classes("items-center no-wrap gap-2 w-full"):
                ui.icon("check_box" if chosen else "check_box_outline_blank").classes(
                    "text-primary" if chosen else "ps-muted"
                )
                ui.icon(icon).classes("ps-muted")
                name = ui.label(device.name).classes("text-sm flex-1 ellipsis min-w-0")
                name.props["title"] = device.name
                if lost:
                    ui.label("DISCONNECTED").classes("text-xs font-bold ps-error").tooltip(
                        LOST_HELP
                    )
                elif live:
                    ui.element("span").classes("rec-dot still" if paused else "rec-dot")
                    ui.label("PAUSED" if paused else "REC").classes("text-xs font-bold")
            self.levels[device.id] = (
                ui.linear_progress(
                    value=self.c.levels().get(device.id, 0.0), show_value=False, size="4px"
                )
                .props("instant-feedback rounded color=positive")
                .classes("mt-1")
                .mark("level-" + device_marker(device.id))
            )
            problem = self.c.device_problems().get(device.id)
            if problem:
                ui.label(f"No level: {problem}").classes("text-xs ps-error ellipsis").tooltip(
                    problem
                )

    @staticmethod
    def operable(element: ui.element, action: Callable[[], object], *, role: str) -> None:
        """Make a plain element a control: focusable, with a role, operable by Enter or Space."""
        element.props(f"role={role} tabindex=0")
        element.on("click", action)
        element.on("keydown.enter", action)
        element.on("keydown.space.prevent", action)

    # Selected recording (middle) ---------------------------------------------------------------

    @ui.refreshable_method
    def title_field(self) -> None:
        view = self.shown
        self.title = None
        if view is None:
            return
        saved = view.notes.title or ""
        field = (
            ui.input(value=saved, placeholder=view.title)
            .props(f'borderless dense maxlength={TITLE_MAX} aria-label="Title"')
            .classes("title-input w-full -mb-3")
            .mark(f"title:{view.id}")
        )
        edit = self.title = TitleEdit(view.id, saved, field)
        field.on("focus", lambda: setattr(edit, "focused", True))
        field.on("blur", lambda: self.rename(edit))
        field.on("keydown.enter", lambda: field.run_method("blur"))
        field.on("keydown.escape", lambda: self.revert(edit))

    @ui.refreshable_method
    def detail(self) -> None:
        self.progress = None
        view = self.shown
        if view is None:
            self.welcome()
            return
        details = self.guard(lambda: self.c.details(view.id)) if view.info else None
        self.heading(view, details)
        self.actions(view, details)
        status = view.status
        state = status.state if status else None
        if status is not None and state is JobState.RUNNING:
            with ui.column().classes("w-full gap-1"):
                bar = ui.linear_progress(value=status.progress, show_value=False, size="6px")
                stage = ui.label(stage_text(status)).classes("text-xs ps-muted")
            self.progress = (view.id, bar.props("rounded"), stage)
        if status is not None and status.error and state is JobState.FAILED:
            ui.label(status.error).classes("text-sm ps-error whitespace-pre-wrap").mark(
                f"error:{view.id}"
            )
        if view.problem:
            ui.label(view.problem).classes("text-sm ps-error")
        self.summary(view)
        if state is JobState.DONE or (details is not None and details.transcript is not None):
            self.transcript(view.id, details)

    def welcome(self) -> None:
        with ui.column().classes("w-full items-center text-center gap-2 pt-24"):
            ui.icon("graphic_eq").classes("text-6xl ps-muted")
            ui.label("Ready to record").classes("text-xl font-semibold")
            ui.label(
                "Tick the microphones and speakers to record in the panel on the right (the speaker"
                " icon in the header opens it in a narrow window), then press Record. "
                "Recordings are transcribed when you stop."
            ).classes("ps-muted max-w-md")
            setup = self.c.setup()
            if not setup.model_ready:
                ui.label(
                    f"{setup.model.label} downloads with the first transcription "
                    f"(about {setup.model.download_gb:.1f} GB)."
                ).classes("text-sm ps-muted").mark("model-download")

    def heading(self, view: RunView, details: RunDetails | None) -> None:
        with ui.column().classes("w-full gap-1"):
            ui.label(self.meta(view)).classes("text-sm ps-muted")
            with ui.row().classes("gap-2 pt-1"):
                text = status_text(view.info, view.status, recording=view.recording)
                self.stat("radio_button_checked", text)
                if details is not None and details.transcript is not None:
                    self.stat("notes", count_label(details.words, "word"))
                    self.stat("group", count_label(details.speakers, "speaker"))
                if (
                    details is not None
                    and view.info is not None
                    and not view.info.audio_deleted
                    and view.recording is None  # the size of a growing file would be stale
                ):
                    self.stat("save", format_bytes(details.audio_bytes))

    @staticmethod
    def stat(icon: str, text: str) -> None:
        with ui.element("span").classes("stat"):
            ui.icon(icon).classes("text-sm")
            ui.label(text)

    def actions(self, view: RunView, details: RunDetails | None) -> None:
        state = view.status.state if view.status else None
        transcribed = details is not None and details.transcript is not None
        with ui.row().classes("w-full items-center gap-2 py-1"):
            if state in {JobState.QUEUED, JobState.RUNNING}:
                ui.button(
                    "Abort", icon="close", color=None, on_click=lambda r=view.id: self.abort(r)
                ).props("outline no-caps").classes("ps-error").mark(f"abort:{view.id}")
            elif view.recording is None:
                if view.info is not None:
                    self.run_actions(view, transcribed=transcribed, state=state)
                ui.space()
                self.delete_buttons(view, transcribed=transcribed)

    def run_actions(self, view: RunView, *, transcribed: bool, state: JobState | None) -> None:
        if view.info is not None and not view.info.audio_deleted:
            self.transcribe_button(view.id, again=state is JobState.DONE)
        if transcribed:
            ui.button(
                "Summarize again" if view.notes.summary else "Summarize",
                icon="auto_awesome",
                on_click=lambda r=view.id: self.summarize(r),
            ).props(
                "unelevated no-caps color=deep-purple"
                + (" loading" if view.id in self.summarizing else "")
            ).mark(f"summarize:{view.id}").tooltip(
                f"Write a summary and a title with {MODEL_NAMES[self.c.summary_model]}"
            )
            ui.button(
                "Copy text",
                icon="content_copy",
                on_click=lambda r=view.id: self.copy_transcript(r),
            ).props("flat no-caps").mark(f"copy:{view.id}")
        if transcribed or view.notes.summary is not None:
            ui.button(
                "Copy Markdown",
                icon="description",
                on_click=lambda r=view.id: self.copy_markdown(r),
            ).props("flat no-caps").mark(f"copy-md:{view.id}").tooltip(
                "Title, summary and transcript as a Markdown note, e.g. for Obsidian"
            )

    def delete_buttons(self, view: RunView, *, transcribed: bool) -> None:
        run_id, title = view.id, view.title
        if view.info is not None and transcribed and not view.info.audio_deleted:
            ui.button(
                "Delete audio",
                icon="music_off",
                color=None,
                on_click=lambda: self.ask(
                    f"Delete the audio files of '{title}'? The transcript stays, but the "
                    "recording cannot be transcribed again. This cannot be undone.",
                    lambda: self.c.delete_audio(run_id),
                ),
            ).props("flat no-caps").classes("ps-muted").mark(f"delete-audio:{run_id}")
        ui.button(
            "Delete",
            icon="delete",
            color=None,
            on_click=lambda: self.ask(
                f"Delete the recording '{title}' with its audio and transcript? "
                "This cannot be undone.",
                lambda: self.c.delete_run(run_id),
            ),
        ).props("flat no-caps").classes("ps-error").mark(f"delete:{run_id}")

    def transcribe_button(self, run_id: str, *, again: bool) -> None:
        """Transcribe with the model from the settings, or pick another one from the arrow."""
        with (
            ui.dropdown_button(
                "Transcribe again" if again else "Transcribe",
                icon="subtitles",
                split=True,
                on_click=lambda: self.transcribe(run_id),
            )
            .props("outline no-caps" if again else "unelevated no-caps")
            .mark(f"transcribe:{run_id}")
        ):
            for model in self.c.models():
                ui.item(
                    f"With {model.label}", on_click=lambda m=model.id: self.transcribe(run_id, m)
                ).mark(f"transcribe-with:{run_id}:{model.id}")

    def summary(self, view: RunView) -> None:
        summary = view.notes.summary
        if summary is None:
            return
        with ui.column().classes("ps-card w-full p-4 gap-1").mark(f"summary:{view.id}"):
            with ui.row().classes("items-center w-full no-wrap"):
                # The model's own sections ('Summary', 'Decisions', ...) follow, so no second one.
                ui.label("Notes").classes("ps-section")
                model = MODEL_NAMES.get(summary.model, summary.model)
                ui.label(f"{model} · {format_created(summary.created)}").classes(
                    "text-xs ps-muted ml-2"
                )
                ui.space()
                ui.button(
                    icon="content_copy",
                    on_click=lambda: self.copy(summary.markdown, "Summary"),
                ).props('flat round dense size=sm aria-label="Copy the summary"').mark(
                    f"copy-summary:{view.id}"
                ).tooltip("Copy the summary")
            ui.markdown(summary.markdown).classes("summary w-full")

    def transcript(self, run_id: str, details: RunDetails | None) -> None:
        with ui.column().classes("w-full gap-2 pt-2"):
            ui.label("Transcript").classes("ps-section")
            if details is None or details.transcript is None:
                ui.label(MISSING_TRANSCRIPT).classes("text-sm ps-error")
                return
            ui.html(transcript_html(details.transcript)).classes("transcript w-full").mark(
                f"text:{run_id}"
            )

    # Settings ----------------------------------------------------------------------------------

    def settings_dialog(self) -> None:
        with ui.dialog() as self.settings_box, ui.card().classes("w-[40rem] max-w-full gap-3"):
            with ui.row().classes("items-center w-full"):
                ui.label("Settings").classes("text-lg font-semibold")
                ui.space()
                ui.button(icon="close", on_click=self.settings_box.close).props(
                    'flat round dense aria-label="Close the settings"'
                ).mark("settings-close")
            self.settings()
        self.settings_box.on_value_change(self.settings_toggled)

    def open_settings(self) -> None:
        self.settings.refresh()
        self.settings_box.open()

    def settings_toggled(self, event: ValueChangeEventArguments[bool]) -> None:
        if not event.value and self.worker_unsaved():
            self.notify(UNSAVED_WORKER, kind="warning", timeout=8000)

    def worker_unsaved(self) -> bool:
        saved = self.c.transcription
        return self.remote_pending or (
            self.remote_draft is not None
            and self.remote_draft != (saved.remote_url, saved.remote_token)
        )

    @ui.refreshable_method
    def settings(self) -> None:
        settings = self.c.transcription
        options = settings.options
        remote = settings.backend == "remote" or self.remote_pending
        ui.label("Transcription").classes("ps-section")
        with ui.row().classes("w-full gap-4 items-end"):
            ui.select(
                dict(BACKEND_LABELS),
                value="remote" if remote else "local",
                label="Transcribe on",
                on_change=lambda e: self.choose_backend(e.value),
            ).classes("w-40").mark("backend")
            ui.select(
                device_choices(options.device),
                value=options.device,
                label="Worker device" if remote else "Device",
                on_change=lambda e: self.change(lambda: self.c.set_device(e.value)),
            ).classes("w-48").mark("compute-device")
        with ui.row().classes("w-full gap-4 items-end"):
            ui.select(
                dict(LANGUAGES),
                value=options.language,
                label="Language",
                on_change=lambda e: self.change(
                    lambda: self.c.set_language(e.value), rerender=True
                ),
            ).classes("w-36").mark("language")
            ui.select(
                {p.id: p.label for p in self.c.models()},
                value=options.model,
                label="Model",
                on_change=lambda e: self.change(lambda: self.c.set_model(e.value), rerender=True),
            ).classes("flex-1").mark("model")
        ui.label(preset(options.model).note).classes("text-xs ps-muted")
        if remote:
            self.remote_fields()
        with ui.row().classes("w-full gap-6 items-center"):
            ui.switch(
                "Separate speakers",
                value=options.diarize,
                on_change=lambda e: self.change(lambda: self.c.set_diarize(enabled=e.value)),
            ).mark("diarize")
            ui.switch(
                "Transcribe automatically after recording",
                value=settings.auto_transcribe,
                on_change=lambda e: self.change(
                    lambda: self.c.set_auto_transcribe(enabled=e.value)
                ),
            ).mark("auto-transcribe")
        self.speaker_setup()
        ui.label("Summaries").classes("ps-section pt-2")
        ui.select(
            dict(SUMMARY_MODELS),
            value=self.c.summary_model,
            label="Claude model",
            on_change=lambda e: self.change(lambda: self.c.set_summary_model(e.value)),
        ).classes("w-72").mark("summary-model")
        ui.label(
            "Summaries run through your Claude Code login (the 'claude' command); the transcript "
            "is sent to Claude."
        ).classes("text-xs ps-muted")

    def speaker_setup(self) -> None:
        if self.c.setup().speakers_ready and not self.replacing_token:
            if self.c.token_stored():
                self.stored_token()
            return
        with ui.column().classes("ps-card w-full p-3 gap-2").mark("speaker-setup"):
            ui.label("Speaker separation needs a free Hugging Face token").classes("font-medium")
            with ui.column().classes("gap-1 text-sm"):
                with ui.row().classes("gap-1"):
                    ui.label("1. Create an account:")
                    ui.link("huggingface.co/join", SIGNUP_URL, new_tab=True)
                with ui.row().classes("gap-1"):
                    ui.label("2. Accept the model's terms:")
                    ui.link("pyannote speaker model", TERMS_URL, new_tab=True)
                with ui.row().classes("gap-1"):
                    ui.label("3. Create a token with Read access:")
                    ui.link("Access tokens", TOKENS_URL, new_tab=True)
            with ui.row().classes("w-full items-end gap-2 no-wrap"):
                token = (
                    ui.input("Hugging Face token", password=True, password_toggle_button=True)
                    .classes("flex-1")
                    .mark("hf-token")
                )
                ui.button(
                    "Check and save", on_click=lambda: self.connect_hugging_face(token.value)
                ).props("unelevated no-caps").mark("hf-save")
            ui.label("Or turn off 'Separate speakers' above.").classes("text-xs ps-muted")

    def stored_token(self) -> None:
        with ui.row().classes("w-full items-center gap-2"):
            ui.label("A Hugging Face token is stored.").classes("text-sm").mark("hf-stored")
            ui.button("Replace", on_click=self.replace_token).props("flat dense no-caps").mark(
                "hf-replace"
            )

    def replace_token(self) -> None:
        self.replacing_token = True
        self.settings.refresh()

    async def connect_hugging_face(self, token: str) -> None:
        try:
            await run.io_bound(self.c.connect_hugging_face, token)  # asks Hugging Face
        except USER_ERRORS as error:
            self.fail(error, persistent=True)
            return
        self.notify("Speaker separation is ready.", kind="positive")
        self.replacing_token = False
        self.settings.refresh()
        self.setup_chip.refresh()

    def remote_fields(self) -> None:
        saved = self.c.transcription
        url_text, token_text = self.remote_draft or (saved.remote_url, saved.remote_token)
        with ui.row().classes("w-full gap-4 items-end"):
            url = ui.input(
                "Worker URL", value=url_text, placeholder=f"http://gpu-box:{DEFAULT_PORT}"
            )
            url.classes("flex-1").mark("remote-url")
            token = (
                ui.input(
                    "Worker token", value=token_text, password=True, password_toggle_button=True
                )
                .classes("w-56")
                .mark("remote-token")
            )

            def keep() -> None:
                self.remote_draft = (str(url.value or ""), str(token.value or ""))

            url.on_value_change(keep)
            token.on_value_change(keep)
            # No re-render on failure here: the typed text must stay for correcting.
            ui.button("Save", on_click=lambda: self.save_remote(url.value, token.value)).props(
                "flat no-caps"
            ).mark("remote-save")
        if self.remote_pending:
            ui.label("Enter the worker's URL and press Save to transcribe on the worker.").classes(
                "text-xs ps-muted"
            )

    def save_remote(self, url: str, token: str) -> None:
        if not self.ok(lambda: self.c.set_remote(url, token)):
            return
        self.remote_pending = False
        self.remote_draft = None
        self.notify("Remote worker saved.", kind="positive")
        self.settings.refresh()
        self.setup_chip.refresh()
        self.detail.refresh()

    def choose_backend(self, backend: Backend) -> None:
        """Switch where to transcribe; the worker needs its URL first, so it waits for Save."""
        if backend == "remote" and not self.c.transcription.remote_url:
            self.remote_pending = True
            self.settings.refresh()
            return
        self.remote_pending = False
        self.change(lambda: self.c.set_backend(backend), rerender=True)

    # Confirmation ------------------------------------------------------------------------------

    def confirmation(self) -> None:
        """One dialog for every destructive action; `ask` fills in the question."""
        with ui.dialog() as self.confirm_dialog, ui.card().classes("gap-4 max-w-md"):
            self.confirm_text = ui.label("")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=self.confirm_dialog.close).props("flat no-caps")
                self.confirm_button = (
                    ui.button("Delete", color="negative", on_click=self.confirm)
                    .props("no-caps autofocus")
                    .mark("confirm")
                )

    def ask(self, question: str, action: Callable[[], None], *, label: str = "Delete") -> None:
        self._confirmed = action
        self.confirm_text.set_text(question)
        self.confirm_button.set_text(label)
        self.confirm_dialog.open()

    async def confirm(self) -> None:
        self.confirm_dialog.close()
        action, self._confirmed = self._confirmed, None
        if action is not None:
            await self.offload(action)
        await self.refresh_recorder()

    # Text --------------------------------------------------------------------------------------

    @staticmethod
    def searchable(view: RunView) -> str:
        words = [view.title, view.id]
        if view.info is not None:
            words.append(format_created(view.info.created))
        return " ".join(words).casefold()

    @staticmethod
    def when(view: RunView) -> str:
        if view.info is None:
            return view.id
        parts = [] if view.title_is_date else [format_created(view.info.created)]
        if view.recording is None:  # a running recording's length is the header clock
            parts.append(format_duration(view.info.duration_s))
        return " · ".join(parts) or "In progress"

    @staticmethod
    def meta(view: RunView) -> str:
        if view.info is None:
            return view.id
        if view.info.source == "import":
            source = "imported from " + ", ".join(t.device_name for t in view.info.tracks)
        else:
            source = ", ".join(t.label for t in view.info.tracks)
        parts = [format_created(view.info.created)]
        if view.recording is None:
            parts.append(format_duration(view.info.duration_s))
        parts.append(source)
        if view.status is not None and view.status.state is JobState.DONE and view.status.model:
            parts.append(view.status.model)
        if view.info.audio_deleted:
            parts.append("audio deleted")
        return " · ".join(parts)

    # Actions -----------------------------------------------------------------------------------

    def notify(
        self,
        message: str,
        *,
        kind: Kind,
        timeout: int = 5000,
        close_button: str | bool = False,
    ) -> None:
        """Notify from anywhere, also after an `await`: the page's client says which window."""
        with self.client:
            ui.notify(
                message, type=kind, multi_line=True, timeout=timeout, close_button=close_button
            )

    def guard[T](self, action: Callable[[], T]) -> T | None:
        """Run a user action; expected failures become a notification instead of a crash."""
        try:
            return action()
        except USER_ERRORS as error:
            self.fail(error)
            return None

    def fail(self, error: Exception, *, persistent: bool = False) -> None:
        """Tell the user what went wrong, and keep the traceback in the log for a bug report."""
        logger.warning("Action failed: %s", error, exc_info=error)
        if persistent:
            self.notify(str(error), kind="negative", timeout=0, close_button="OK")
        else:
            self.notify(str(error), kind="negative", timeout=8000)

    def ok(self, action: Callable[[], object]) -> bool:
        """Run a user action that returns nothing; say whether it worked."""

        def apply() -> bool:
            action()
            return True

        return self.guard(apply) is True

    def change(self, action: Callable[[], None], *, rerender: bool = False) -> None:
        """Apply a settings change; if it fails, re-render so the controls show what is saved."""
        if not self.ok(action) or rerender:
            self.settings.refresh()
        self.setup_chip.refresh()
        self.detail.refresh()

    def select(self, run_id: str) -> None:
        self.choose(run_id)
        self.show_run(force=True)

    def choose(self, run_id: str) -> None:
        """Mark a recording as selected; the list is not rebuilt, so it keeps its scroll."""
        if self.title is not None:
            self.rename(self.title)  # what is typed belongs to the recording being left
        for key, selected in ((self.selected, False), (run_id, True)):
            item = self.items.get(key or "")
            if item is not None:
                self.mark_selected(item, selected=selected)
        self.selected = run_id

    @staticmethod
    def mark_selected(item: ui.element, *, selected: bool) -> None:
        if selected:
            item.classes(add="selected")
        else:
            item.classes(remove="selected")
        item.props(f"aria-current={str(selected).lower()}")

    def search(self, query: str) -> None:
        self.query = query.strip()
        self.shown_count = PAGE_SIZE
        self.run_list.refresh()

    def show_more(self) -> None:
        self.shown_count += PAGE_SIZE
        self.run_list.refresh()

    async def read_runs(self) -> list[RunView] | None:
        """List the recordings off the event loop, which a big folder would block; None on error."""
        self.reading += 1
        try:
            return await run.io_bound(self.c.runs)
        except USER_ERRORS as error:
            self.fail(error)
            return None
        finally:
            self.reading -= 1

    def show_list(self, views: list[RunView] | None) -> None:
        self.listing_failed = views is None
        self.views = views or []

    def read_selected(self) -> RunView | None:
        selected = self.selected
        return self.guard(lambda: self.c.run(selected)) if selected is not None else None

    async def refresh_runs(self) -> None:
        """Read the folder again, then redraw the list and the selected recording."""
        self._reloads += 1
        ticket = self._reloads
        views = await self.read_runs()
        if ticket != self._reloads:  # a newer read is on its way; this one may be out of date
            return
        self.keep_selection(views)
        self.show_list(views)
        self.run_list.refresh()
        self.show_run()

    def keep_selection(self, views: list[RunView] | None) -> None:
        """If the selected recording is gone, select the next older one, else the newer one."""
        if views is None or self.selected is None or any(v.id == self.selected for v in views):
            return
        old = next((n for n, v in enumerate(self.views) if v.id == self.selected), 0)
        if views:
            self.choose(views[min(old, len(views) - 1)].id)
        else:
            self.selected = None

    def show_run(self, *, force: bool = False) -> None:
        """Redraw the selected recording; a title field in use keeps its text and focus."""
        view = self.read_selected()
        if view is not None and view == self.shown and not force:  # nothing shown: the welcome
            return
        self.shown = view
        edit = self.title
        if not (edit and view and edit.run_id == view.id and edit.busy()):
            self.title_field.refresh()
        self.detail.refresh()

    def rename(self, edit: TitleEdit) -> None:
        """Save the typed title if it differs from the saved one, and show what is saved."""
        edit.focused = False
        typed = clean_title(str(edit.field.value or ""))
        if typed != edit.saved and self.ok(lambda: self.c.set_title(edit.run_id, typed)):
            edit.saved = typed
            self.retitle(edit.run_id, typed)
        edit.field.set_value(edit.saved)

    @staticmethod
    def revert(edit: TitleEdit) -> None:
        """Drop what was typed and leave the field."""
        edit.field.set_value(edit.saved)
        edit.field.run_method("blur")

    def retitle(self, run_id: str, title: str) -> None:
        """Show a new title in the list at once, without reading the folder."""
        self.views = [
            replace(view, notes=view.notes.model_copy(update={"title": title or None}))
            if view.id == run_id
            else view
            for view in self.views
        ]
        self.run_list.refresh()

    async def offload[T](self, action: Callable[[], T]) -> T | None:
        """Run a recorder call that opens or closes devices off the event loop.

        Calls queue, so they keep their order, and the buttons are disabled meanwhile.
        """
        async with self._busy:
            self.update_controls()
            try:
                return await run.io_bound(action)
            except USER_ERRORS as error:
                self.fail(error)
                return None

    async def toggle(self, device_id: str) -> None:
        if device_id in self.c.selected and device_id in self.c.recorder_status().devices:
            name = next((d.name for d in self.c.devices if d.id == device_id), device_id)
            self.ask(
                f"Stop recording '{name}'? Its track ends here; ticking it again starts a new one.",
                lambda: self.c.toggle_device(device_id),
                label="Remove",
            )
            return
        await self.offload(lambda: self.c.toggle_device(device_id))
        await self.refresh_recorder()
        row = self.rows.get(device_id)
        if row is not None:  # the rows were rebuilt; keep the keyboard where it was
            row.run_method("focus")

    async def refresh_devices(self) -> None:
        if self.c.recorder_status().state is not RecorderState.IDLE:
            self.notify("Newly plugged devices show up once the recording is stopped.", kind="info")
            return  # the list must keep the devices the recording still holds
        try:
            # Reopening every device's meter takes a moment; keep the page responsive meanwhile.
            await run.io_bound(self.c.refresh_devices)
        except USER_ERRORS as error:
            self.fail(error)
        self.sources.refresh()
        self.update_controls()  # Record depends on which selected devices are plugged in

    async def start(self) -> None:
        if self._busy.locked():  # a second press of a button that is about to be disabled
            return
        run_id = await self.offload(self.c.start_recording)
        if run_id is not None:
            self.choose(run_id)
        await self.refresh_recorder()

    async def pause_or_resume(self) -> None:
        if self._busy.locked():
            return
        await self.offload(self.c.pause_or_resume)
        await self.refresh_recorder()

    async def stop(self) -> None:
        if self._busy.locked():
            return
        saved = await self.offload(self.c.stop_recording)
        if saved is not None:
            self.show_saved(saved)
        await self.refresh_recorder()

    def show_saved(self, saved: Saved) -> None:
        """Show a stored recording as done, and what to fix if it was not transcribed."""
        self.choose(saved.info.id)
        if saved.problem:
            self.notify(saved.problem, kind="warning", timeout=0, close_button="OK")

    async def transcribe(self, run_id: str, model: str | None = None) -> None:
        self.guard(lambda: self.c.transcribe(run_id, model))
        await self.refresh_runs()

    def abort(self, run_id: str) -> None:
        self.guard(lambda: self.c.abort(run_id))

    async def summarize(self, run_id: str) -> None:
        shown = run_id in self.summarizing  # a refused second press must not hide the first
        self.summarizing.add(run_id)
        self.detail.refresh()
        try:
            # Claude takes seconds to minutes; the window stays usable meanwhile.
            notes = await run.io_bound(self.c.summarize, run_id)
        except USER_ERRORS as error:
            self.fail(error, persistent=True)
        else:
            name = f" of '{notes.title}'" if notes.title else ""
            self.notify(f"Summary{name} ready.", kind="positive")
        finally:
            if not shown:
                self.summarizing.discard(run_id)
        self.detail.refresh()  # the button stops loading even when the summary failed
        await self.refresh_runs()

    async def copy_transcript(self, run_id: str) -> None:
        text = self.guard(lambda: self.c.transcript_text(run_id))
        if text is not None:
            await self.copy(text, "Transcript")

    async def copy_markdown(self, run_id: str) -> None:
        note = self.guard(lambda: self.c.markdown(run_id))
        if note is not None:
            await self.copy(note, "Markdown note")

    async def copy(self, text: str, what: str) -> None:
        if await self.clipboard.copy(text):
            self.notify(f"{what} copied to the clipboard.", kind="positive")
        else:
            self.notify(
                f"{what} could not be copied: the window refused to use the clipboard. "
                "Select the text and copy it by hand.",
                kind="negative",
                timeout=8000,
            )

    async def browse(self) -> None:
        folder = await self.dialogs.pick_folder(self.c.save_dir)
        if folder is not None:
            self.guard(lambda: self.c.set_save_dir(folder))
            self.folder.refresh()
            await self.refresh_runs()

    async def add_file(self) -> None:
        source = await self.dialogs.pick_audio_file()
        if source is None:
            return
        with self.client:
            adding = ui.notification(f"Adding {source.name} ...", spinner=True, timeout=None)
        try:
            saved = await run.io_bound(self.c.import_file, source)
        except USER_ERRORS as error:
            self.fail(error)
        else:
            self.choose(saved.info.id)
            self.notify(
                f"Added {source.name}. {saved.problem or ''}".strip(),
                kind="warning" if saved.problem else "positive",
                timeout=0 if saved.problem else 5000,
                close_button="OK" if saved.problem else False,
            )
        finally:
            adding.dismiss()
        await self.refresh_runs()

    # Live updates ------------------------------------------------------------------------------

    async def refresh_recorder(self) -> None:
        """Redraw everything that shows the recorder, the recordings list included."""
        self._recorder_key = ()
        await self.tick()

    async def tick(self) -> None:
        if self.c.claim_device_look():
            await self.look_for_devices()
        status = self.c.recorder_status()
        recorder_key = self.recorder_key(status)
        recorder_changed = recorder_key != self._recorder_key
        if recorder_changed:
            self._recorder_key = recorder_key
            self.sources.refresh()
            self.folder.refresh()
        self.update_controls()
        self.report_devices(status)
        levels = self.c.levels()
        for device_id, bar in self.levels.items():
            bar.set_value(levels.get(device_id, 0.0))
        self.clock.set_text(self.clock_text(status))
        statuses = self.c.job_statuses()
        jobs_key = self.jobs_key(statuses)
        if recorder_changed or jobs_key != self._jobs_key:  # the entry shows both states
            self._jobs_key = jobs_key
            await self.refresh_runs()
        if self.progress is not None:
            run_id, bar, stage = self.progress
            current = statuses.get(run_id)
            if current is not None:
                bar.set_value(current.progress)
                stage.set_text(stage_text(current))
        for run_id, current in statuses.items():
            badge = self.badges.get(run_id)
            if badge is not None and current.state is JobState.RUNNING:
                badge.set_text(running_text(current.progress))

    async def look_for_devices(self) -> None:
        """List the devices again to find selected ones that are missing, without a word.

        A list that cannot be read says so in the devices pane, which every window redraws.
        """
        await run.io_bound(self.c.look_for_devices)

    def recorder_key(self, status: RecorderStatus) -> tuple[object, ...]:
        return (
            status.state,
            status.devices,
            status.lost,
            status.error,
            frozenset(self.c.selected),
            status.run_id,
            tuple(self.c.devices),  # listed again by another window or by a look
            self.c.device_error,
        )

    def jobs_key(self, statuses: dict[str, JobStatus]) -> tuple[object, ...]:
        states = tuple(sorted((run_id, s.state) for run_id, s in statuses.items()))
        return (states, self.c.revision)

    def report_devices(self, status: RecorderStatus) -> None:
        for device in self.c.devices:
            if device.id in status.lost - self._lost_reported:
                self.notify(
                    f"{device.name} disconnected during the recording. PyScribe keeps trying "
                    "to open it again; until then its track records silence.",
                    kind="warning",
                    timeout=10000,
                )
            elif device.id in (self._lost_reported - status.lost) & status.devices:
                self.notify(f"{device.name} is back and recorded again.", kind="positive")
        self._lost_reported = status.lost
        for device_id, reason in status.lost_reasons.items():
            if self._reasons_reported.get(device_id) != reason:
                self.notify(reason, kind="warning", timeout=0, close_button="OK")
        self._reasons_reported = dict(status.lost_reasons)
        for device in self.c.devices:
            if device.id in status.silent - self._silent_reported:
                self.notify(
                    f"Nothing has played on {device.name} for a minute. On a call, the call may "
                    "use another output of the same headset (Bluetooth hands-free): select that "
                    "one too.",
                    kind="warning",
                    timeout=15000,
                    close_button="OK",
                )
        self._silent_reported = status.silent
        if status.notice is not None and status.notice != self._notice_reported:
            self.notify(status.notice, kind="warning", timeout=0, close_button="OK")
        self._notice_reported = status.notice
        if status.error is not None and status.error != self._error_reported:
            self.notify(status.error, kind="negative", timeout=0, close_button="OK")
        self._error_reported = status.error

    @staticmethod
    def clock_text(status: RecorderStatus) -> str:
        if status.state is RecorderState.IDLE:
            return ""
        if status.error is not None:
            prefix = "STOPPED"
        else:
            prefix = "PAUSED" if status.state is RecorderState.PAUSED else "REC"
        return f"{prefix} {format_duration(status.elapsed_s)}"


def device_choices(current: ComputeDevice) -> dict[ComputeDevice, str]:
    """Offer the graphics card unless this computer can never have one (a Mac)."""
    if sys.platform == "darwin" and current is not ComputeDevice.CUDA:
        return {ComputeDevice.CPU: DEVICE_LABELS[ComputeDevice.CPU]}
    return dict(DEVICE_LABELS)


def device_marker(device_id: str) -> str:
    """Test marker for a device row; markers are space-separated, so device names are folded."""
    return "device-" + re.sub(r"\W+", "_", device_id)
