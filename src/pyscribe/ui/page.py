"""The PyScribe window.

Recording controls on top, recordings on the left, the selected recording in the middle,
microphones and speakers on the right.
"""

import re
from collections.abc import Callable
from typing import Literal

from nicegui import run, ui
from pydantic import ValidationError

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState
from pyscribe.domain.notes import SUMMARY_MODELS
from pyscribe.domain.transcript import format_duration
from pyscribe.domain.transcription import LANGUAGES, ComputeDevice, preset
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.engine.hub import SIGNUP_URL, TERMS_URL, TOKENS_URL, HubError
from pyscribe.jobs.protocol import DEFAULT_PORT
from pyscribe.jobs.remote import RemoteError
from pyscribe.storage.runs import RunStoreError
from pyscribe.storage.settings import Backend, SettingsError
from pyscribe.summary.claude_cli import SummaryError
from pyscribe.ui.controller import AppController, RunDetails, RunView
from pyscribe.ui.formatting import format_bytes, format_created, status_text, transcript_html
from pyscribe.ui.ports import Clipboard, Dialogs
from pyscribe.ui.theme import CSS

TICK_S = 0.2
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
STATUS_COLORS = {
    "Recording": "red",
    "Paused": "orange",
    "Queued": "blue-grey",
    "Transcribing": "primary",
    "Transcribed": "positive",
    "Failed": "negative",
    "Aborted": "orange",
    "Interrupted": "orange",
    "Unreadable": "negative",
}
LOST_HELP = (
    "This device stopped delivering audio (unplugged, disabled, or reset by a call app). "
    "PyScribe opens it again every few seconds and continues its track once audio arrives; "
    "until then the track records silence, so everything stays aligned."
)


class Page:
    def __init__(self, controller: AppController, dialogs: Dialogs, clipboard: Clipboard) -> None:
        self.c = controller
        self.dialogs = dialogs
        self.clipboard = clipboard
        self.levels: dict[str, ui.linear_progress] = {}
        self.progress: tuple[str, ui.linear_progress, ui.label] | None = None
        self.selected: str | None = None
        self.shown = PAGE_SIZE
        self.query = ""
        self.summarizing: set[str] = set()
        self._recorder_key: tuple[object, ...] = ()
        self._jobs_key: tuple[object, ...] = ()
        self._lost_reported: frozenset[str] = frozenset()
        self._error_reported: str | None = None
        self._confirmed: Callable[[], None] | None = None

    # Layout ------------------------------------------------------------------------------------

    def render(self) -> None:
        ui.add_css(CSS)
        views = self.guard(self.c.runs) or []
        self.selected = views[0].id if views else None
        with ui.left_drawer(bordered=True).props("width=320").classes("ps-drawer") as self.left:
            self.recordings()
        with ui.right_drawer(bordered=True).props("width=300").classes("ps-drawer") as self.right:
            self.sources()
        with ui.header().classes("ps-header items-center gap-2 px-3 py-2"):
            ui.button(icon="menu", on_click=self.left.toggle).props("flat round dense").tooltip(
                "Recordings"
            )
            ui.label("PyScribe").classes("text-lg font-semibold tracking-tight mr-4")
            self.controls()
            self.clock = (
                ui.label(self.clock_text(self.c.recorder_status()))
                .classes("clock text-base ml-2")
                .mark("clock")
            )
            ui.space()
            self.setup_chip()
            ui.button(icon="tune", on_click=self.open_settings).props("flat round").mark(
                "settings"
            ).tooltip("Settings")
            ui.button(icon="graphic_eq", on_click=self.right.toggle).props(
                "flat round dense"
            ).tooltip("Microphones and speakers")
        with ui.column().classes("w-full max-w-5xl mx-auto px-6 py-5 gap-4") as self.main:
            self.detail()
        self.settings_dialog()
        self.confirmation()
        ui.timer(TICK_S, self.tick)

    @ui.refreshable_method
    def controls(self) -> None:
        state = self.c.recorder_status().state
        idle = state is RecorderState.IDLE
        paused = state is RecorderState.PAUSED
        ui.button("Record", icon="fiber_manual_record", on_click=self.start).props(
            "color=negative unelevated rounded no-caps"
        ).mark("start").set_enabled(idle and bool(self.c.recordable_devices()))
        ui.button(
            "Resume" if paused else "Pause",
            icon="play_arrow" if paused else "pause",
            on_click=self.pause_or_resume,
        ).props("outline rounded no-caps").mark("pause").set_enabled(not idle)
        ui.button("Stop", icon="stop", on_click=self.stop).props("outline rounded no-caps").mark(
            "stop"
        ).set_enabled(not idle)

    @ui.refreshable_method
    def setup_chip(self) -> None:
        if not self.c.setup().speakers_ready:
            ui.button("Setup needed", icon="warning", on_click=self.open_settings).props(
                "flat no-caps color=warning"
            ).mark("setup-needed").tooltip("Speaker separation needs a Hugging Face token")

    # Recordings (left) -------------------------------------------------------------------------

    @ui.refreshable_method
    def recordings(self) -> None:
        with ui.column().classes("w-full h-full gap-2 no-wrap"):
            with ui.row().classes("items-center w-full no-wrap"):
                ui.label("Recordings").classes("ps-section")
                ui.space()
                ui.button(icon="refresh", on_click=self.refresh_runs).props(
                    "flat round dense size=sm"
                ).mark("refresh-runs").tooltip("Reload the folder")
                ui.button(icon="upload_file", on_click=self.add_file).props(
                    "flat round dense size=sm"
                ).mark("add-file").tooltip("Add an audio or video file")
            ui.input(
                placeholder="Search",
                value=self.query,
                on_change=lambda e: self.search(str(e.value or "")),
            ).props("dense outlined clearable debounce=250").classes("w-full").mark("search")
            views = self.guard(self.c.runs)
            with ui.column().classes("w-full gap-1 grow overflow-auto no-wrap"):
                if views is not None:
                    self.run_list(views)
            self.folder()

    def run_list(self, views: list[RunView]) -> None:
        if not views:
            ui.label("Nothing recorded yet. Pick devices on the right and press Record.").classes(
                "text-sm ps-muted p-2"
            )
            return
        needle = self.query.casefold()
        matches = [v for v in views if needle in self.searchable(v)]
        if not matches:
            ui.label("No recording matches.").classes("text-sm ps-muted p-2")
        for view in matches[: self.shown]:
            self.run_item(view)
        hidden = len(matches) - self.shown
        if hidden > 0:
            ui.button(f"Show {min(hidden, PAGE_SIZE)} older", on_click=self.show_more).props(
                "flat dense no-caps"
            ).classes("w-full").mark("show-more")

    def run_item(self, view: RunView) -> None:
        text = status_text(view.info, view.status, recording=view.recording)
        classes = "run-item selected" if view.id == self.selected else "run-item"
        item = ui.element("div").classes(classes).mark(f"run:{view.id}")
        item.on("click", lambda _, r=view.id: self.select(r))
        with item, ui.row().classes("items-center no-wrap gap-2 w-full"):
            with ui.column().classes("gap-0 min-w-0 flex-1"):
                ui.label(view.title).classes("run-title ellipsis w-full").tooltip(view.title)
                ui.label(self.when(view)).classes("text-xs ps-muted")
            ui.badge(text, color=STATUS_COLORS.get(text, "grey")).props("rounded").mark(
                f"status:{view.id}"
            )

    def folder(self) -> None:
        with ui.row().classes("items-center w-full no-wrap gap-1 pt-2"):
            ui.icon("folder").classes("ps-muted")
            folder = str(self.c.save_dir)
            ui.label(folder).classes("text-xs ps-muted ellipsis min-w-0 flex-1").style(
                "direction: rtl; text-align: left"  # keep the end of a long path visible
            ).tooltip(folder).mark("save-dir")
            ui.button("Change", on_click=self.browse).props("flat dense no-caps size=sm").mark(
                "browse"
            ).set_enabled(self.c.recorder_status().state is RecorderState.IDLE)

    # Sources (right) ---------------------------------------------------------------------------

    @ui.refreshable_method
    def sources(self) -> None:
        status = self.c.recorder_status()
        self.levels.clear()
        for kind, title, icon in (
            (DeviceKind.INPUT, "Microphones", "mic"),
            (DeviceKind.OUTPUT, "Speakers (system audio)", "volume_up"),
        ):
            with ui.row().classes("items-center w-full no-wrap pt-2"):
                ui.label(title).classes("ps-section")
                ui.space()
                if kind is DeviceKind.INPUT:
                    ui.button(icon="refresh", on_click=self.refresh_devices).props(
                        "flat round dense size=sm"
                    ).mark("refresh-devices").tooltip("Look for new devices")
            devices = self.c.devices_of(kind)
            with ui.column().classes("w-full gap-1"):
                if not devices:
                    ui.label("No devices found.").classes("text-sm ps-muted")
                for device in devices:
                    self.device_row(device, status, icon)

    def device_row(self, device: AudioDevice, status: RecorderStatus, icon: str) -> None:
        live = device.id in status.devices
        lost = device.id in status.lost
        paused = status.state is RecorderState.PAUSED
        chosen = device.id in self.c.selected
        classes = ["device-row"] + (["selected"] if chosen else [])
        if live:
            classes += ["lost"] if lost else ["paused"] if paused else ["recording"]
        row = ui.element("div").classes(" ".join(classes)).mark(device_marker(device.id))
        row.on("click", lambda _, d=device.id: self.toggle(d))
        with row:
            with ui.row().classes("items-center no-wrap gap-2 w-full"):
                ui.icon("check_box" if chosen else "check_box_outline_blank").classes(
                    "text-primary" if chosen else "ps-muted"
                )
                ui.icon(icon).classes("ps-muted")
                ui.label(device.name).classes("text-sm flex-1 ellipsis min-w-0").tooltip(
                    device.name
                )
                if lost:
                    ui.label("DISCONNECTED").classes("text-xs font-bold text-negative").tooltip(
                        LOST_HELP
                    )
                elif live:
                    ui.element("span").classes("rec-dot still" if paused else "rec-dot")
                    ui.label("PAUSED" if paused else "REC").classes("text-xs font-bold")
            self.levels[device.id] = (
                ui.linear_progress(
                    value=self.c.levels().get(device.id, 0.0), show_value=False, size="4px"
                )
                .props("instant-feedback rounded color=" + ("negative" if live else "positive"))
                .classes("mt-1")
                .mark("level-" + device_marker(device.id))
            )
            problem = self.c.device_problems().get(device.id)
            if problem:
                ui.label(f"No level: {problem}").classes("text-xs text-negative ellipsis").tooltip(
                    problem
                )

    # Selected recording (middle) ---------------------------------------------------------------

    @ui.refreshable_method
    def detail(self) -> None:
        self.progress = None
        views = self.guard(self.c.runs) or []
        view = next((v for v in views if v.id == self.selected), None)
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
                stage = ui.label(status.stage).classes("text-xs ps-muted")
            self.progress = (view.id, bar.props("rounded"), stage)
        if status is not None and status.error and state is JobState.FAILED:
            ui.label(status.error).classes("text-sm text-negative whitespace-pre-wrap").mark(
                f"error:{view.id}"
            )
        if view.problem:
            ui.label(view.problem).classes("text-sm text-negative")
        self.summary(view)
        if state is JobState.DONE or (details is not None and details.transcript is not None):
            self.transcript(view.id, details)

    def welcome(self) -> None:
        with ui.column().classes("w-full items-center text-center gap-2 pt-24"):
            ui.icon("graphic_eq").classes("text-6xl ps-muted")
            ui.label("Ready to record").classes("text-xl font-semibold")
            ui.label(
                "Tick the microphones and speakers to record on the right, then press Record. "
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
            title = (
                ui.input(value=view.notes.title or "", placeholder=view.title)
                .props("borderless dense")
                .classes("title-input w-full")
                .mark(f"title:{view.id}")
            )
            title.on("blur", lambda _, r=view.id, t=title: self.rename(r, str(t.value or "")))
            title.on("keydown.enter", lambda _, t=title: t.run_method("blur"))
            ui.label(self.meta(view)).classes("text-sm ps-muted")
            with ui.row().classes("gap-2 pt-1"):
                text = status_text(view.info, view.status, recording=view.recording)
                self.stat("radio_button_checked", text)
                if details is not None and details.transcript is not None:
                    self.stat("notes", f"{details.words:,} words")
                    self.stat("group", f"{details.speakers} speakers")
                if details is not None and view.info is not None and not view.info.audio_deleted:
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
                ui.button("Abort", icon="close", on_click=lambda r=view.id: self.abort(r)).props(
                    "outline color=negative no-caps"
                ).mark(f"abort:{view.id}")
            elif view.info is not None and view.recording is None:
                if not view.info.audio_deleted:
                    self.transcribe_button(view.id, again=state is JobState.DONE)
                if transcribed:
                    ui.button(
                        "Summarize",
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
                ui.button(
                    "Copy Markdown",
                    icon="description",
                    on_click=lambda r=view.id: self.copy_markdown(r),
                ).props("flat no-caps").mark(f"copy-md:{view.id}").tooltip(
                    "Title, summary and transcript as a Markdown note, e.g. for Obsidian"
                )
                ui.space()
                self.delete_buttons(view, transcribed=transcribed)

    def delete_buttons(self, view: RunView, *, transcribed: bool) -> None:
        run_id, title = view.id, view.title
        if view.info is not None and transcribed and not view.info.audio_deleted:
            ui.button(
                "Delete audio",
                icon="music_off",
                on_click=lambda: self.ask(
                    f"Delete the audio files of '{title}'? The transcript stays, but the "
                    "recording cannot be transcribed again. This cannot be undone.",
                    lambda: self.c.delete_audio(run_id),
                ),
            ).props("flat no-caps color=grey-7").mark(f"delete-audio:{run_id}")
        ui.button(
            "Delete",
            icon="delete",
            on_click=lambda: self.ask(
                f"Delete the recording '{title}' with its audio and transcript? "
                "This cannot be undone.",
                lambda: self.c.delete_run(run_id),
            ),
        ).props("flat no-caps color=negative").mark(f"delete:{run_id}")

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
                ui.label("Summary").classes("ps-section")
                model = MODEL_NAMES.get(summary.model, summary.model)
                ui.label(f"{model} · {format_created(summary.created)}").classes(
                    "text-xs ps-muted ml-2"
                )
                ui.space()
                ui.button(
                    icon="content_copy",
                    on_click=lambda: self.copy(summary.markdown, "Summary"),
                ).props("flat round dense size=sm").mark(f"copy-summary:{view.id}").tooltip(
                    "Copy the summary"
                )
            ui.markdown(summary.markdown).classes("summary w-full")

    def transcript(self, run_id: str, details: RunDetails | None) -> None:
        with ui.column().classes("w-full gap-2 pt-2"):
            ui.label("Transcript").classes("ps-section")
            if details is None or details.transcript is None:
                ui.label("The transcript file is missing or unreadable.").classes(
                    "text-sm text-negative"
                )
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
                    "flat round dense"
                ).mark("settings-close")
            self.settings()

    def open_settings(self) -> None:
        self.settings.refresh()
        self.settings_box.open()

    @ui.refreshable_method
    def settings(self) -> None:
        settings = self.c.transcription
        options = settings.options
        remote = settings.backend == "remote"
        ui.label("Transcription").classes("ps-section")
        with ui.row().classes("w-full gap-4 items-end"):
            ui.select(
                dict(BACKEND_LABELS),
                value=settings.backend,
                label="Transcribe on",
                on_change=lambda e: self.change(lambda: self.c.set_backend(e.value), rerender=True),
            ).classes("w-40").mark("backend")
            ui.select(
                dict(DEVICE_LABELS),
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
            "Summaries run through your Claude Code login (the `claude` command); the transcript "
            "is sent to Claude."
        ).classes("text-xs ps-muted")

    def speaker_setup(self) -> None:
        if self.c.setup().speakers_ready:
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
                    ui.input("Token", password=True, password_toggle_button=True)
                    .classes("flex-1")
                    .mark("hf-token")
                )
                ui.button(
                    "Check and save", on_click=lambda: self.connect_hugging_face(token.value)
                ).props("unelevated no-caps").mark("hf-save")
            ui.label("Or turn off 'Separate speakers' above.").classes("text-xs ps-muted")

    async def connect_hugging_face(self, token: str) -> None:
        try:
            await run.io_bound(self.c.connect_hugging_face, token)  # asks Hugging Face
        except USER_ERRORS as error:
            self.notify_later(str(error), kind="negative", timeout=0, close_button="OK")
            return
        self.notify_later("Speaker separation is ready.", kind="positive")
        self.settings.refresh()
        self.setup_chip.refresh()

    def remote_fields(self) -> None:
        settings = self.c.transcription
        with ui.row().classes("w-full gap-4 items-end"):
            url = ui.input(
                "Worker URL",
                value=settings.remote_url,
                placeholder=f"http://gpu-box:{DEFAULT_PORT}",
            )
            url.classes("flex-1").mark("remote-url")
            token = (
                ui.input(
                    "Token",
                    value=settings.remote_token,
                    password=True,
                    password_toggle_button=True,
                )
                .classes("w-56")
                .mark("remote-token")
            )
            # No re-render on failure here: the typed text must stay for correcting.
            ui.button(
                "Save",
                on_click=lambda: self.guard(lambda: self.c.set_remote(url.value, token.value)),
            ).props("flat").mark("remote-save")

    # Confirmation ------------------------------------------------------------------------------

    def confirmation(self) -> None:
        """One dialog for every destructive action; `ask` fills in the question."""
        with ui.dialog() as self.confirm_dialog, ui.card().classes("gap-4 max-w-md"):
            self.confirm_text = ui.label("")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=self.confirm_dialog.close).props("flat")
                ui.button("Delete", color="negative", on_click=self.confirm).mark("confirm")

    def ask(self, question: str, action: Callable[[], None]) -> None:
        self._confirmed = action
        self.confirm_text.set_text(question)
        self.confirm_dialog.open()

    def confirm(self) -> None:
        self.confirm_dialog.close()
        action, self._confirmed = self._confirmed, None
        if action is not None:
            self.guard(action)
        self.refresh_runs()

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
        parts = [format_created(view.info.created)]
        if view.recording is None:  # a running recording's length is the header clock
            parts.append(format_duration(view.info.duration_s))
        return " · ".join(parts)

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

    def guard[T](self, action: Callable[[], T]) -> T | None:
        """Run a user action; expected failures become a notification instead of a crash."""
        try:
            return action()
        except USER_ERRORS as error:
            ui.notify(str(error), type="negative", multi_line=True, timeout=8000)
            return None

    def change(self, action: Callable[[], None], *, rerender: bool = False) -> None:
        """Apply a settings change; if it fails, re-render so the controls show what is saved."""

        def apply() -> bool:
            action()
            return True

        if self.guard(apply) is None or rerender:
            self.settings.refresh()
        self.setup_chip.refresh()

    def select(self, run_id: str) -> None:
        self.selected = run_id
        self.refresh_runs()

    def search(self, query: str) -> None:
        self.query = query.strip()
        self.shown = PAGE_SIZE
        self.recordings.refresh()

    def show_more(self) -> None:
        self.shown += PAGE_SIZE
        self.recordings.refresh()

    def refresh_runs(self) -> None:
        self.recordings.refresh()
        self.detail.refresh()

    def rename(self, run_id: str, title: str) -> None:
        self.guard(lambda: self.c.set_title(run_id, title))
        self.refresh_runs()

    def toggle(self, device_id: str) -> None:
        self.guard(lambda: self.c.toggle_device(device_id))
        self.refresh_recorder()

    async def refresh_devices(self) -> None:
        if self.c.recorder_status().state is not RecorderState.IDLE:
            ui.notify("Newly plugged devices show up once the recording is stopped.")
        try:
            # Reopening every device's meter takes a moment; keep the page responsive meanwhile.
            await run.io_bound(self.c.refresh_devices)
        except USER_ERRORS as error:
            self.notify_later(str(error), kind="negative", timeout=8000)
        self.sources.refresh()

    def start(self) -> None:
        run_id = self.guard(self.c.start_recording)
        if run_id is not None:
            self.selected = run_id
        self.refresh_recorder()
        self.refresh_runs()

    def pause_or_resume(self) -> None:
        self.guard(self.c.pause_or_resume)
        self.refresh_recorder()

    def stop(self) -> None:
        self.guard(self.c.stop_recording)
        self.refresh_recorder()
        self.refresh_runs()

    def transcribe(self, run_id: str, model: str | None = None) -> None:
        self.guard(lambda: self.c.transcribe(run_id, model))
        self.refresh_runs()

    def abort(self, run_id: str) -> None:
        self.guard(lambda: self.c.abort(run_id))

    async def summarize(self, run_id: str) -> None:
        if run_id in self.summarizing:
            return
        self.summarizing.add(run_id)
        self.detail.refresh()
        try:
            # Claude takes seconds to minutes; the window stays usable meanwhile.
            await run.io_bound(self.c.summarize, run_id)
        except USER_ERRORS as error:
            self.notify_later(str(error), kind="negative", timeout=0, close_button="OK")
        else:
            self.notify_later("Summary ready.", kind="positive")
        finally:
            self.summarizing.discard(run_id)
        self.refresh_runs()

    def copy_transcript(self, run_id: str) -> None:
        text = self.guard(lambda: self.c.transcript_text(run_id))
        if text is None:
            ui.notify("The transcript file is missing or unreadable.", type="negative")
            return
        self.copy(text, "Transcript")

    def copy_markdown(self, run_id: str) -> None:
        note = self.guard(lambda: self.c.markdown(run_id))
        if note is not None:
            self.copy(note, "Markdown note")

    def notify_later(
        self,
        message: str,
        *,
        kind: Literal["positive", "negative"],
        timeout: int = 5000,
        close_button: str | bool = False,
    ) -> None:
        """Notify after an `await`: the page's own element tells NiceGUI which window it is."""
        with self.main:
            ui.notify(
                message, type=kind, multi_line=True, timeout=timeout, close_button=close_button
            )

    def copy(self, text: str, what: str) -> None:
        self.clipboard.copy(text)
        ui.notify(f"{what} copied to the clipboard.", type="positive")

    async def browse(self) -> None:
        folder = await self.dialogs.pick_folder(self.c.save_dir)
        if folder is not None:
            self.guard(lambda: self.c.set_save_dir(folder))
            self.refresh_runs()

    async def add_file(self) -> None:
        source = await self.dialogs.pick_audio_file()
        if source is None:
            return
        try:
            info = await run.io_bound(self.c.import_file, source)
        except USER_ERRORS as error:
            self.notify_later(str(error), kind="negative", timeout=8000)
        else:
            self.selected = info.id
        self.refresh_runs()

    # Live updates ------------------------------------------------------------------------------

    def refresh_recorder(self) -> None:
        self._recorder_key = ()
        self.tick()

    def tick(self) -> None:
        status = self.c.recorder_status()
        recorder_key = (
            status.state,
            status.devices,
            status.lost,
            status.error,
            frozenset(self.c.selected),
            status.run_id,
        )
        if recorder_key != self._recorder_key:
            self._recorder_key = recorder_key
            self.controls.refresh()
            self.sources.refresh()
            self.refresh_runs()  # the entry being recorded shows the recorder's state
        self.report_devices(status)
        levels = self.c.levels()
        for device_id, bar in self.levels.items():
            bar.set_value(levels.get(device_id, 0.0))
        self.clock.set_text(self.clock_text(status))
        statuses = self.c.job_statuses()
        jobs_key = tuple(sorted((run_id, s.state) for run_id, s in statuses.items()))
        if jobs_key != self._jobs_key:
            self._jobs_key = jobs_key
            self.refresh_runs()
        if self.progress is not None:
            run_id, bar, stage = self.progress
            current = statuses.get(run_id)
            if current is not None:
                bar.set_value(current.progress)
                stage.set_text(current.stage)

    def report_devices(self, status: RecorderStatus) -> None:
        for device in self.c.devices:
            if device.id in status.lost - self._lost_reported:
                ui.notify(
                    f"{device.name} disconnected during the recording. PyScribe keeps trying "
                    "to open it again; until then its track records silence.",
                    type="warning",
                    multi_line=True,
                    timeout=10000,
                )
            elif device.id in (self._lost_reported - status.lost) & status.devices:
                ui.notify(f"{device.name} is back and recorded again.", type="positive")
        self._lost_reported = status.lost
        if status.error is not None and status.error != self._error_reported:
            ui.notify(status.error, type="negative", multi_line=True, timeout=0, close_button="OK")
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


def device_marker(device_id: str) -> str:
    """Test marker for a device row; markers are space-separated, so device names are folded."""
    return "device-" + re.sub(r"\W+", "_", device_id)


def build_page(controller: AppController, dialogs: Dialogs, clipboard: Clipboard) -> None:
    Page(controller, dialogs, clipboard).render()
