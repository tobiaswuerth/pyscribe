"""The single PyScribe page: recording controls, device tiles, transcription settings, runs."""

import re
from collections.abc import Callable

from nicegui import run, ui
from pydantic import ValidationError

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import AudioDevice, DeviceKind, RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcription import LANGUAGES, ComputeDevice, preset
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.jobs.protocol import DEFAULT_PORT
from pyscribe.jobs.remote import RemoteError
from pyscribe.storage.runs import RunStoreError
from pyscribe.storage.settings import Backend, SettingsError
from pyscribe.ui.controller import AppController, RunView
from pyscribe.ui.formatting import format_created, format_duration, status_text
from pyscribe.ui.ports import Clipboard, Dialogs

TICK_S = 0.2
USER_ERRORS = (
    ValueError,
    OSError,
    InvalidTransitionError,
    RemoteError,
    AudioDecodeError,
    SettingsError,
    RunStoreError,
    ValidationError,
)
BACKEND_LABELS: dict[Backend, str] = {"local": "This PC", "remote": "Remote worker"}
DEVICE_LABELS = {ComputeDevice.CUDA: "Graphics card (GPU)", ComputeDevice.CPU: "Processor (CPU)"}
STATUS_COLORS = {
    "Recording": "red",
    "Queued": "blue-grey",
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

CSS = """
.device-tile { width: 15rem; border: 2px solid transparent;
               transition: border-color .15s, box-shadow .15s; }
.device-tile:hover { border-color: rgba(128,128,128,.35); }
.device-tile.selected { border-color: var(--q-primary); }
.device-tile.recording { border-color: #e53935; box-shadow: 0 0 0 4px rgba(229,57,53,.22); }
.device-tile.paused { border-color: #fb8c00; }
.device-tile.lost { border: 2px dashed #e53935; }
.rec-dot { width: .7rem; height: .7rem; border-radius: 50%; background: #e53935; flex: none;
           animation: rec-pulse 1.2s ease-in-out infinite; }
.rec-dot.still { background: #fb8c00; animation: none; }
@keyframes rec-pulse { 0%, 100% { opacity: 1; } 50% { opacity: .25; } }
.transcript textarea { font-family: ui-monospace, Consolas, monospace; font-size: .85rem; }
"""


class Page:
    def __init__(self, controller: AppController, dialogs: Dialogs, clipboard: Clipboard) -> None:
        self.c = controller
        self.dialogs = dialogs
        self.clipboard = clipboard
        self.levels: dict[str, ui.linear_progress] = {}
        self.progress: dict[str, tuple[ui.linear_progress, ui.label]] = {}
        self.expanded: set[str] = set()
        self.settings_open = False
        self._recorder_key: tuple[object, ...] = ()
        self._jobs_key: tuple[object, ...] = ()
        self._lost_reported: frozenset[str] = frozenset()
        self._error_reported: str | None = None
        self._confirmed: Callable[[], None] | None = None

    # Layout ------------------------------------------------------------------------------------

    def render(self) -> None:
        ui.add_css(CSS)
        with ui.header().classes("items-center justify-between px-6"):
            ui.label("PyScribe").classes("text-xl font-semibold tracking-wide")
            status = self.c.recorder_status()
            self.clock = (
                ui.label(self.clock_text(status)).classes("font-mono text-lg").mark("clock")
            )
        with ui.column().classes("w-full max-w-6xl mx-auto p-4 gap-5"):
            self.controls()
            self.devices()
            self.settings()
            self.runs()
        self.confirmation()
        ui.timer(TICK_S, self.tick)

    @ui.refreshable_method
    def controls(self) -> None:
        state = self.c.recorder_status().state
        idle = state is RecorderState.IDLE
        with ui.card().classes("w-full"), ui.row().classes("items-center gap-3 w-full no-wrap"):
            ui.button("Record", icon="fiber_manual_record", on_click=self.start).props(
                "color=negative unelevated"
            ).classes("shrink-0").mark("start").set_enabled(
                idle and bool(self.c.recordable_devices())
            )
            paused = state is RecorderState.PAUSED
            ui.button(
                "Resume" if paused else "Pause",
                icon="play_arrow" if paused else "pause",
                on_click=self.pause_or_resume,
            ).props("outline").classes("shrink-0").mark("pause").set_enabled(not idle)
            ui.button("Stop", icon="stop", on_click=self.stop).props("outline").classes(
                "shrink-0"
            ).mark("stop").set_enabled(not idle)
            ui.space()
            ui.icon("folder").classes("text-xl opacity-70")
            folder = str(self.c.save_dir)
            ui.label(folder).classes("text-sm opacity-80 ellipsis min-w-0 select-all").style(
                "direction: rtl; max-width: 28rem"  # keep the end of a long path visible
            ).tooltip(folder).mark("save-dir")
            ui.button("Change...", on_click=self.browse).props("flat dense").classes(
                "shrink-0"
            ).mark("browse").set_enabled(idle)

    @ui.refreshable_method
    def devices(self) -> None:
        status = self.c.recorder_status()
        self.levels.clear()
        for kind, title, icon in (
            (DeviceKind.INPUT, "Microphones", "mic"),
            (DeviceKind.OUTPUT, "Speakers (system audio)", "volume_up"),
        ):
            with ui.row().classes("items-center gap-2"):
                ui.icon(icon).classes("text-lg opacity-70")
                ui.label(title).classes("text-base font-medium")
                if kind is DeviceKind.INPUT:
                    ui.button(icon="refresh", on_click=self.refresh_devices).props(
                        "flat round dense size=sm"
                    ).mark("refresh-devices").tooltip("Refresh devices")
            devices = self.c.devices_of(kind)
            with ui.row().classes("gap-3"):
                if not devices:
                    ui.label("No devices found.").classes("text-sm opacity-60")
                for device in devices:
                    self.tile(device, status, icon)

    def tile(self, device: AudioDevice, status: RecorderStatus, icon: str) -> None:
        live = device.id in status.devices
        lost = device.id in status.lost
        paused = status.state is RecorderState.PAUSED
        classes = ["device-tile", "cursor-pointer"]
        classes += ["selected"] if device.id in self.c.selected else []
        if live:
            classes += ["lost"] if lost else ["paused"] if paused else ["recording"]
        card = ui.card().classes(" ".join(classes)).mark(device_marker(device.id))
        card.on("click", lambda _, d=device.id: self.toggle(d))
        with card:
            with ui.row().classes("items-center no-wrap gap-2 w-full"):
                ui.icon(icon).classes("text-lg")
                ui.label(device.name).classes("text-sm font-medium flex-1 ellipsis").tooltip(
                    device.name
                )
                if lost:
                    ui.icon("link_off").classes("text-negative")
                    ui.label("DISCONNECTED").classes("text-xs font-bold text-negative").tooltip(
                        LOST_HELP
                    )
                elif live:
                    ui.element("span").classes("rec-dot still" if paused else "rec-dot")
                    ui.label("PAUSED" if paused else "REC").classes("text-xs font-bold")
            self.levels[device.id] = (
                ui.linear_progress(
                    value=self.c.levels().get(device.id, 0.0), show_value=False, size="6px"
                )
                .props("instant-feedback color=" + ("negative" if live else "positive"))
                .mark("level-" + device_marker(device.id))
            )
            problem = self.c.device_problems().get(device.id)
            if problem:
                ui.label(f"No level: {problem}").classes("text-xs text-negative ellipsis").tooltip(
                    problem
                )

    @ui.refreshable_method
    def settings(self) -> None:
        settings = self.c.transcription
        options = settings.options
        with (
            ui.expansion(
                "Transcription settings",
                icon="tune",
                value=self.settings_open,
                on_value_change=lambda e: setattr(self, "settings_open", bool(e.value)),
            )
            .classes("w-full")
            .mark("settings"),
            ui.column().classes("w-full gap-2"),
        ):
            remote = settings.backend == "remote"
            with ui.row().classes("w-full gap-4 items-end"):
                ui.select(
                    dict(BACKEND_LABELS),
                    value=settings.backend,
                    label="Transcribe on",
                    on_change=lambda e: self.change(
                        lambda: self.c.set_backend(e.value), rerender=True
                    ),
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
                    on_change=lambda e: self.change(
                        lambda: self.c.set_model(e.value), rerender=True
                    ),
                ).classes("flex-1").mark("model")
            ui.label(preset(options.model).note).classes("text-xs opacity-70")
            if remote:
                with ui.row().classes("w-full gap-4"):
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
                        .classes("w-64")
                        .mark("remote-token")
                    )
                    # No re-render on failure here: the typed text must stay for correcting.
                    ui.button(
                        "Save",
                        on_click=lambda: self.guard(
                            lambda: self.c.set_remote(url.value, token.value)
                        ),
                    ).props("flat").mark("remote-save")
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

    @ui.refreshable_method
    def runs(self) -> None:
        self.progress.clear()
        with ui.row().classes("items-center w-full"):
            ui.label("Recordings").classes("text-base font-medium")
            ui.button(icon="refresh", on_click=self.runs.refresh).props(
                "flat round dense size=sm"
            ).mark("refresh-runs").tooltip("Reload the folder")
            ui.space()
            ui.button("Add audio file...", icon="upload_file", on_click=self.add_file).props(
                "outline"
            ).mark("add-file")
        views = self.guard(self.c.runs)
        if views is None:
            return
        if not views:
            ui.label("Nothing recorded yet. Pick devices above and press Record.").classes(
                "text-sm opacity-60"
            )
            return
        for view in views:
            self.run_card(view)

    def run_card(self, view: RunView) -> None:
        status = view.status
        state = status.state if status else None
        text = status_text(view.info, status, recording=view.recording)
        with ui.card().classes("w-full gap-2").mark(f"run:{view.id}"):
            with ui.row().classes("items-center w-full gap-3"):
                with ui.column().classes("gap-0 flex-1"):
                    title = format_created(view.info.created) if view.info else view.id
                    ui.label(title).classes("font-medium")
                    ui.label(self.subtitle(view)).classes("text-xs opacity-70")
                ui.badge(text, color=STATUS_COLORS.get(text, "primary")).mark(f"status:{view.id}")
                if state in {JobState.QUEUED, JobState.RUNNING}:
                    ui.button(
                        "Abort", icon="close", on_click=lambda r=view.id: self.abort(r)
                    ).props("outline color=negative").mark(f"abort:{view.id}")
                elif view.info is not None and view.recording is None:
                    if not view.info.audio_deleted:
                        self.transcribe_button(view.id, again=state is JobState.DONE)
                    self.delete_menu(view, title=format_created(view.info.created))
            if status is not None and state is JobState.RUNNING:
                bar = ui.linear_progress(value=status.progress, show_value=False, size="6px")
                stage = ui.label(status.stage).classes("text-xs opacity-70")
                self.progress[view.id] = (bar, stage)
            if status is not None and status.error and state is JobState.FAILED:
                ui.label(status.error).classes("text-sm text-negative whitespace-pre-wrap").mark(
                    f"error:{view.id}"
                )
            if view.problem:
                ui.label(view.problem).classes("text-sm text-negative")
            if state is JobState.DONE:
                self.transcript(view.id)

    def transcript(self, run_id: str) -> None:
        opened = run_id in self.expanded
        with (
            ui.expansion(
                "Transcript",
                icon="article",
                value=opened,
                on_value_change=lambda e, r=run_id: self.expand(r, opened=e.value),
            )
            .classes("w-full")
            .mark(f"transcript:{run_id}")
        ):
            if not opened:
                return
            text = self.guard(lambda: self.c.transcript_text(run_id))
            if text is None:
                ui.label("The transcript file is missing or unreadable.").classes(
                    "text-sm text-negative"
                )
                return
            ui.button(
                "Copy to clipboard", icon="content_copy", on_click=lambda: self.copy(text)
            ).props("flat").mark(f"copy:{run_id}")
            ui.textarea(value=text).props("readonly outlined autogrow").classes(
                "w-full transcript"
            ).mark(f"text:{run_id}")

    def transcribe_button(self, run_id: str, *, again: bool) -> None:
        """Transcribe with the model from the settings, or pick another one from the arrow."""
        with (
            ui.dropdown_button(
                "Transcribe again" if again else "Transcribe",
                icon="subtitles",
                split=True,
                on_click=lambda: self.transcribe(run_id),
            )
            .props("outline" if again else "unelevated")
            .mark(f"transcribe:{run_id}")
        ):
            for model in self.c.models():
                ui.item(
                    f"With {model.label}", on_click=lambda m=model.id: self.transcribe(run_id, m)
                ).mark(f"transcribe-with:{run_id}:{model.id}")

    def delete_menu(self, view: RunView, *, title: str) -> None:
        run_id = view.id
        with (
            ui.button(icon="more_vert").props("flat round dense").mark(f"more:{run_id}"),
            ui.menu(),
        ):
            if view.status is not None and view.status.state is JobState.DONE:
                ui.menu_item(
                    "Delete audio files...",
                    on_click=lambda: self.ask(
                        f"Delete the audio files of {title}? The transcript stays, but the "
                        "recording cannot be transcribed again. This cannot be undone.",
                        lambda: self.c.delete_audio(run_id),
                    ),
                ).mark(f"delete-audio:{run_id}")
            ui.menu_item(
                "Delete recording...",
                on_click=lambda: self.ask(
                    f"Delete the recording of {title} with its audio and transcript? "
                    "This cannot be undone.",
                    lambda: self.c.delete_run(run_id),
                ),
            ).mark(f"delete:{run_id}")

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
        self.runs.refresh()

    def subtitle(self, view: RunView) -> str:
        if view.info is None:
            return view.id
        if view.info.source == "import":
            source = "imported from " + ", ".join(t.device_name for t in view.info.tracks)
        else:
            source = ", ".join(t.label for t in view.info.tracks)
        # A running recording's length is the header clock; its saved duration is from the start.
        parts = (
            [source]
            if view.recording is not None
            else [format_duration(view.info.duration_s), source]
        )
        if view.status is not None and view.status.state is JobState.DONE and view.status.model:
            parts.append(view.status.model)
        if view.info.audio_deleted:
            parts.append("audio deleted")
        return " - ".join(parts)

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
            ui.notify(str(error), type="negative", multi_line=True, timeout=8000)
        self.devices.refresh()

    def start(self) -> None:
        self.guard(self.c.start_recording)
        self.refresh_recorder()
        self.runs.refresh()

    def pause_or_resume(self) -> None:
        self.guard(self.c.pause_or_resume)
        self.refresh_recorder()

    def stop(self) -> None:
        self.guard(self.c.stop_recording)
        self.refresh_recorder()
        self.runs.refresh()

    def transcribe(self, run_id: str, model: str | None = None) -> None:
        self.guard(lambda: self.c.transcribe(run_id, model))
        self.runs.refresh()

    def abort(self, run_id: str) -> None:
        self.guard(lambda: self.c.abort(run_id))

    def expand(self, run_id: str, *, opened: bool) -> None:
        if opened:
            self.expanded.add(run_id)
        else:
            self.expanded.discard(run_id)
        self.runs.refresh()

    def copy(self, text: str) -> None:
        self.clipboard.copy(text)
        ui.notify("Transcript copied to the clipboard.", type="positive")

    async def browse(self) -> None:
        folder = await self.dialogs.pick_folder(self.c.save_dir)
        if folder is not None:
            self.guard(lambda: self.c.set_save_dir(folder))
            self.controls.refresh()
            self.runs.refresh()

    async def add_file(self) -> None:
        source = await self.dialogs.pick_audio_file()
        if source is None:
            return
        try:
            await run.io_bound(self.c.import_file, source)
        except USER_ERRORS as error:
            ui.notify(str(error), type="negative", multi_line=True, timeout=8000)
        self.runs.refresh()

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
            self.devices.refresh()
            self.runs.refresh()  # the entry being recorded shows the recorder's state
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
        levels = self.c.levels()
        for device_id, bar in self.levels.items():
            bar.set_value(levels.get(device_id, 0.0))
        self.clock.set_text(self.clock_text(status))
        statuses = self.c.job_statuses()
        jobs_key = tuple(sorted((run_id, s.state) for run_id, s in statuses.items()))
        if jobs_key != self._jobs_key:
            self._jobs_key = jobs_key
            self.runs.refresh()
        for run_id, (bar, stage) in self.progress.items():
            current = statuses.get(run_id)
            if current is not None:
                bar.set_value(current.progress)
                stage.set_text(current.stage)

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
    """Test marker for a device tile; markers are space-separated, so device names are folded."""
    return "device-" + re.sub(r"\W+", "_", device_id)


def build_page(controller: AppController, dialogs: Dialogs, clipboard: Clipboard) -> None:
    Page(controller, dialogs, clipboard).render()
