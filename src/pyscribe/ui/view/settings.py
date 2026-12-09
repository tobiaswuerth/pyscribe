"""The settings dialog: transcription, speaker separation, the worker, summaries and notes."""

from collections.abc import Callable

from nicegui import run, ui
from nicegui.events import ValueChangeEventArguments

from pyscribe.domain.transcription import LANGUAGES, preset
from pyscribe.engine.hub import SIGNUP_URL, TERMS_URL, TOKENS_URL
from pyscribe.jobs.protocol import DEFAULT_PORT
from pyscribe.storage.settings import Backend
from pyscribe.ui.control.transcription import presets_for
from pyscribe.ui.view.describe import device_choices
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.settings_summaries import Change, NotesFolders, SummarySettings
from pyscribe.ui.view.window import Window

BACKEND_LABELS: dict[Backend, str] = {"local": "This PC", "remote": "Remote worker"}
UNSAVED_WORKER = "The worker URL and token are not saved yet. Open Settings and press Save."


class WorkerFields:
    """The remote worker's URL and token, kept as typed until they are saved."""

    def __init__(
        self,
        w: Window,
        redraw: Callable[[], object],
        saved: Callable[[], None],
        change: Change,
    ) -> None:
        """Draw the settings again with `redraw`; `change` applies a change as the dialog does.

        `saved` redraws what a saved worker changes elsewhere.
        """
        self._w = w
        self._redraw = redraw
        self._saved = saved
        self._change = change
        self.pending = False
        """The user chose the remote worker but has not saved its URL yet."""
        self.draft: tuple[str, str] | None = None
        """URL and token as typed, until they are saved."""

    def unsaved(self) -> bool:
        saved = self._w.c.settings.transcription
        return self.pending or (
            self.draft is not None and self.draft != (saved.remote_url, saved.remote_token)
        )

    def render(self) -> None:
        saved = self._w.c.settings.transcription
        url_text, token_text = self.draft or (saved.remote_url, saved.remote_token)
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
                self.draft = (str(url.value or ""), str(token.value or ""))

            url.on_value_change(keep)
            token.on_value_change(keep)
            # No re-render on failure here: the typed text must stay for correcting.
            ui.button("Save", on_click=lambda: self.save(url.value, token.value)).props(
                "outline no-caps"
            ).mark("remote-save")
        if self.pending:
            ui.label("Enter the worker's URL and press Save to transcribe on the worker.").classes(
                "text-xs ps-muted"
            )

    def choose_backend(self, backend: Backend) -> None:
        """Switch where to transcribe; the worker needs its URL first, so it waits for Save."""
        if backend == "remote" and not self._w.c.settings.transcription.remote_url:
            self.pending = True
            self._redraw()
            return
        self.pending = False
        self._change(lambda: self._w.c.transcription.set_backend(backend), rerender=True)

    def save(self, url: str, token: str) -> None:
        if not self._w.feedback.ok(lambda: self._w.c.transcription.set_remote(url, token)):
            return
        self.pending = False
        self.draft = None
        self._w.feedback.notify("Remote worker saved.", kind="positive")
        self._redraw()
        self._saved()


class SpeakerSetupView:
    """The steps to a Hugging Face token for speaker separation, or the token that is stored."""

    def __init__(
        self, w: Window, redraw: Callable[[], object], ready: Callable[[], object]
    ) -> None:
        """`redraw` draws the settings again; `ready` what a stored token changes elsewhere."""
        self._w = w
        self._redraw = redraw
        self._ready = ready
        self.replacing = False
        """The user asked to replace the stored Hugging Face token."""

    def render(self) -> None:
        speakers = self._w.c.speakers
        if speakers.setup().speakers_ready and not self.replacing:
            if speakers.token_stored():
                self.stored()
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
                ui.button("Check and save", on_click=lambda: self.connect(token.value)).props(
                    "unelevated no-caps"
                ).mark("hf-save")
            ui.label("Or turn off 'Separate speakers' above.").classes("text-xs ps-muted")

    def stored(self) -> None:
        with ui.row().classes("w-full items-center gap-2"):
            ui.label("A Hugging Face token is stored.").classes("text-sm").mark("hf-stored")
            ui.button("Replace", on_click=self.replace).props("outline dense no-caps").mark(
                "hf-replace"
            )

    def replace(self) -> None:
        self.replacing = True
        self._redraw()

    async def connect(self, token: str) -> None:
        try:
            await run.io_bound(self._w.c.speakers.connect, token)  # asks Hugging Face
        except USER_ERRORS as error:
            self._w.feedback.fail(error, persistent=True)
            return
        self._w.feedback.notify("Speaker separation is ready.", kind="positive")
        self.replacing = False
        self._redraw()
        self._ready()


class SettingsDialog:
    """The dialog behind the header's settings button; every change is saved at once."""

    def __init__(
        self, w: Window, detail: Callable[[], None], choose_notes_dir: Callable[[], object]
    ) -> None:
        """`detail` redraws the middle after a change; `choose_notes_dir` adds a notes folder."""
        self._w = w
        self._detail = detail
        self.worker = WorkerFields(w, self.content.refresh, self._after_worker, self.change)
        self.speakers = SpeakerSetupView(w, self.content.refresh, self.chip.refresh)
        self.summaries = SummarySettings(w, self.change)
        self.notes = NotesFolders(w, self.change, choose_notes_dir)

    def _after_worker(self) -> None:
        _ = self.chip.refresh()
        self._detail()

    @ui.refreshable_method
    def chip(self) -> None:
        """Show 'Setup needed' in the header while speaker separation lacks its token."""
        if not self._w.c.speakers.setup().speakers_ready:
            ui.button("Setup needed", icon="warning", color=None, on_click=self.open).props(
                "outline no-caps"
            ).classes("ps-warning").mark("setup-needed").tooltip(
                "Speaker separation needs a Hugging Face token"
            )

    def render(self) -> None:
        with ui.dialog() as self.box, ui.card().classes("w-[40rem] max-w-full gap-3"):
            with ui.row().classes("items-center w-full"):
                ui.label("Settings").classes("text-lg font-semibold")
                ui.space()
                ui.button(icon="close", on_click=self.box.close).props(
                    'flat round dense aria-label="Close the settings"'
                ).mark("settings-close")
            self.content()
        _ = self.box.on_value_change(self.toggled)

    def open(self) -> None:
        _ = self.content.refresh()
        _ = self.box.open()

    def toggled(self, event: ValueChangeEventArguments[bool]) -> None:
        if not event.value and self.worker.unsaved():
            self._w.feedback.notify(UNSAVED_WORKER, kind="warning", timeout=8000)

    def change(
        self, action: Callable[[], None], *, rerender: bool = False, typed: bool = False
    ) -> None:
        """Apply a settings change; if it fails, re-render so the controls show what is saved.

        Text typed into a field (`typed`) that is refused stays there for correcting.
        """
        worked = self._w.feedback.ok(action)
        if (rerender and worked) or not (worked or typed):
            _ = self.content.refresh()
        _ = self.chip.refresh()
        self._detail()

    @ui.refreshable_method
    def content(self) -> None:
        self._transcription()
        self.speakers.render()
        self.summaries.render()
        self.notes.render()

    def _transcription(self) -> None:
        c = self._w.c
        settings = c.settings.transcription
        options = settings.options
        remote = settings.backend == "remote" or self.worker.pending
        ui.label("Transcription").classes("ps-section")
        with ui.row().classes("w-full gap-4 items-end"):
            ui.select(
                dict(BACKEND_LABELS),
                value="remote" if remote else "local",
                label="Transcribe on",
                on_change=lambda e: self.worker.choose_backend(e.value),
            ).classes("w-40").mark("backend")
            ui.select(
                device_choices(options.device),
                value=options.device,
                label="Worker device" if remote else "Device",
                on_change=lambda e: self.change(lambda: c.transcription.set_device(e.value)),
            ).classes("w-48").mark("compute-device")
        with ui.row().classes("w-full gap-4 items-end"):
            ui.select(
                dict(LANGUAGES),
                value=options.language,
                label="Language",
                on_change=lambda e: self.change(
                    lambda: c.transcription.set_language(e.value), rerender=True
                ),
            ).classes("w-36").mark("language")
            ui.select(
                {p.id: p.label for p in presets_for(options.language)},
                value=options.model,
                label="Model",
                on_change=lambda e: self.change(
                    lambda: c.transcription.set_model(e.value), rerender=True
                ),
            ).classes("flex-1").mark("model")
        ui.label(preset(options.model).note).classes("text-xs ps-muted")
        if remote:
            self.worker.render()
        with ui.row().classes("w-full gap-6 items-center"):
            ui.switch(
                "Separate speakers",
                value=options.diarize,
                on_change=lambda e: self.change(
                    lambda: c.transcription.set_diarize(enabled=e.value)
                ),
            ).mark("diarize")
            ui.switch(
                "Transcribe automatically after recording",
                value=settings.auto_transcribe,
                on_change=lambda e: self.change(
                    lambda: c.transcription.set_auto_transcribe(enabled=e.value)
                ),
            ).mark("auto-transcribe")
