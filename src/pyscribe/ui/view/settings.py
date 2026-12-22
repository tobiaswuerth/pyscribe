from collections.abc import Awaitable, Callable

from nicegui import run, ui

from pyscribe.domain.transcription import LANGUAGES, preset
from pyscribe.engine.hub import SIGNUP_URL, TERMS_URL, TOKENS_URL
from pyscribe.jobs.protocol import DEFAULT_PORT
from pyscribe.storage.settings import Backend
from pyscribe.ui.control.notes import NOTES_FOLDERS_KEPT
from pyscribe.ui.control.transcription import presets_for
from pyscribe.ui.formatting import number_word
from pyscribe.ui.view.describe import device_choices
from pyscribe.ui.view.elements import help_tip, operable, text_button
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.settings_audio import AudioDeletion
from pyscribe.ui.view.settings_folder import RecordingsFolder
from pyscribe.ui.view.settings_layout import setting, stage
from pyscribe.ui.view.settings_summaries import Change, NotesFolders, SummarySettings
from pyscribe.ui.view.window import Window

BACKEND_LABELS: dict[Backend, str] = {"local": "This PC", "remote": "Remote worker"}
UNSAVED_WORKER = "The worker URL and token are not saved yet. Open Settings and press Save."


class WorkerFields:
    def __init__(
        self,
        w: Window,
        redraw: Callable[[], object],
        saved: Callable[[], None],
        change: Change,
    ) -> None:
        self._w = w
        self._redraw = redraw
        self._saved = saved
        self._change = change
        self.pending = False
        self.draft: tuple[str, str] | None = None

    def unsaved(self) -> bool:
        saved = self._w.c.settings.transcription
        return self.pending or (
            self.draft is not None and self.draft != (saved.remote_url, saved.remote_token)
        )

    def render(self) -> None:
        saved = self._w.c.settings.transcription
        url_text, token_text = self.draft or (saved.remote_url, saved.remote_token)
        with ui.element("div").classes("ps-setting w-full flex-wrap py-2.5"):
            url = ui.input(
                "Worker URL", value=url_text, placeholder=f"http://gpu-box:{DEFAULT_PORT}"
            )
            url.props("dense outlined").classes("ps-field flex-1").mark("remote-url")
            token = (
                ui.input(
                    "Worker token", value=token_text, password=True, password_toggle_button=True
                )
                .props("dense outlined")
                .classes("ps-field w-48")
                .mark("remote-token")
            )

            def keep() -> None:
                self.draft = (str(url.value or ""), str(token.value or ""))

            url.on_value_change(keep)
            token.on_value_change(keep)
            # No re-render on failure here: the typed text must stay for correcting.
            text_button("Save", lambda: self.save(url.value, token.value), look="filled").mark(
                "remote-save"
            )
            if self.pending:
                ui.label(
                    "Enter the worker's URL and press Save to transcribe on the worker."
                ).classes("text-xs ps-muted w-full")

    def choose_backend(self, backend: Backend) -> None:
        # The worker needs its URL first, so it waits for Save.
        if backend == "remote" and not self._w.c.settings.transcription.remote_url:
            self.pending = True
            self._redraw()
            return
        self.pending = False
        if backend != "remote":
            self.draft = None  # this PC needs no worker: what was typed for one is dropped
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
    def __init__(
        self, w: Window, redraw: Callable[[], object], ready: Callable[[], object]
    ) -> None:
        self._w = w
        self._redraw = redraw
        self._ready = ready
        self.replacing = False

    @ui.refreshable_method
    def render(self) -> None:
        speakers = self._w.c.speakers
        if speakers.setup().speakers_ready and not self.replacing:
            return
        setup = ui.column().classes(
            "w-full items-start gap-2 px-3.5 py-3 border-t border-[var(--ps-line)]"
        )
        with setup.mark("speaker-setup"):
            ui.label("Speaker separation needs a free Hugging Face token").classes(
                "font-semibold ps-warning"
            )
            with ui.column().classes("gap-1 text-xs"):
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
                    .props("dense outlined")
                    .classes("ps-field flex-1")
                    .mark("hf-token")
                )
                text_button(
                    "Check and save", lambda: self.connect(token.value), look="filled"
                ).mark("hf-save")
            ui.label("Or turn off 'Separate speakers' above.").classes("text-xs ps-muted")

    def stored(self) -> None:
        with ui.row().classes("items-center gap-1 no-wrap ps-setting-sub"):
            ui.label("Token stored \u00b7").mark("hf-stored")
            link = ui.label("Replace").classes("ps-link ps-accent").mark("hf-replace")
            operable(link, self.replace, role="button")

    def replace(self) -> None:
        self.replacing = True
        self._redraw()

    async def connect(self, token: str) -> None:
        try:
            await run.io_bound(self._w.c.speakers.connect, token)
        except USER_ERRORS as error:
            self._w.feedback.fail(error, persistent=True)
            return
        self._w.feedback.notify("Speaker separation is ready.", kind="positive")
        self.replacing = False
        self._redraw()
        self._ready()


def apple_gpu_switch(w: Window, change: Change) -> None:
    transcription = w.c.settings.transcription
    with ui.element("div").classes("ps-setting w-full"):
        with ui.element("div").classes("flex-1 min-w-0"):
            ui.label("Transcribe on the Apple GPU (experimental)")
            if not transcription.apple_gpu and transcription.apple_gpu_off_because:
                ui.label(
                    "PyScribe turned it off after it failed, and transcribed on the processor: "
                    f"{transcription.apple_gpu_off_because}. Turn it on to try the GPU again."
                ).classes("ps-setting-sub").mark("apple-gpu-off")
        ui.switch(
            value=transcription.apple_gpu,
            on_change=lambda e: change(
                lambda: w.c.transcription.set_apple_gpu(enabled=e.value), rerender=True
            ),
        ).props('dense aria-label="Transcribe on the Apple GPU"').mark("apple-gpu")


class SettingsView:
    def __init__(
        self,
        w: Window,
        detail: Callable[[], None],
        choose_notes_dir: Callable[[], object],
        close: Callable[[], None],
        relist: Callable[[], Awaitable[None]],
    ) -> None:
        self._w = w
        self._detail = detail
        self.close = close
        self.worker = WorkerFields(w, self.content.refresh, detail, self.change)
        self.speakers = SpeakerSetupView(w, self.content.refresh, detail)
        self.folder = RecordingsFolder(w, self.content.refresh, relist)
        self.summaries = SummarySettings(w, self.change)
        self.notes = NotesFolders(w, self.change, choose_notes_dir)
        self.audio = AudioDeletion(w, self.content.refresh)

    def left(self) -> None:
        self.speakers.replacing = False  # a replacement not finished keeps the stored token
        if self.worker.unsaved():
            self._w.feedback.notify(UNSAVED_WORKER, kind="warning", timeout=8000)

    def change(
        self, action: Callable[[], None], *, rerender: bool = False, typed: bool = False
    ) -> None:
        # Text typed into a field (`typed`) that is refused stays there for correcting.
        worked = self._w.feedback.ok(action)
        if (rerender and worked) or not (worked or typed):
            _ = self.content.refresh()
        self._detail()

    def render(self) -> None:
        with ui.column().classes("w-full max-w-[720px] gap-0").mark("settings-view"):
            with ui.row().classes("items-start no-wrap w-full"):
                with ui.column().classes("gap-1 flex-1"):
                    ui.label("Settings").classes("text-2xl font-bold tracking-tight")
                    ui.label(
                        "Set each stage up once, in the order a recording moves through them."
                    ).classes("ps-muted")
                text_button("Done", self.close, look="filled").mark("settings-close")
            self.content()

    def _app(self) -> None:
        updates = self._w.c.updates
        with (
            ui.column().classes("ps-group gap-0 ml-11 self-stretch"),
            setting("Check for updates", sub="Asks PyPI once a day for the newest version"),
        ):
            ui.switch(
                value=self._w.c.settings.check_updates,
                on_change=lambda e: self.change(lambda: updates.set_enabled(enabled=bool(e.value))),
            ).props('dense aria-label="Check for updates"').mark("check-updates")

    @ui.refreshable_method
    def content(self) -> None:
        with ui.element("div").classes("ps-stages w-full pt-7"):
            self._stages()
        self._app()

    def _stages(self) -> None:
        with stage(1, "Record"):
            self.folder.render()
        with stage(2, "Transcribe"):
            self._transcription()
        with stage(3, "Summarize"):
            self.summaries.render()
        with stage(
            4,
            "Export",
            tip="Notes are saved in these folders as 'YYYYMMDD - title.md', for example into an "
            "Obsidian vault; the folder last saved in comes first, and the last "
            f"{number_word(NOTES_FOLDERS_KEPT)} are kept. "
            "Taking a folder off the list leaves its notes where they are.",
        ):
            self.notes.render()
        with stage(5, "Delete audio", last=True):
            self.audio.render()

    def _transcription(self) -> None:
        c = self._w.c
        settings = c.settings.transcription
        options = settings.options
        remote = settings.backend == "remote" or self.worker.pending
        with setting("Transcribe automatically", sub="When a recording stops"):
            ui.switch(
                value=settings.auto_transcribe,
                on_change=lambda e: self.change(
                    lambda: c.transcription.set_auto_transcribe(enabled=e.value)
                ),
            ).props('dense aria-label="Transcribe automatically"').mark("auto-transcribe")
        with setting("Transcribe on"):
            ui.select(
                dict(BACKEND_LABELS),
                value="remote" if remote else "local",
                on_change=lambda e: self.worker.choose_backend(e.value),
            ).props('dense outlined aria-label="Transcribe on"').classes("ps-field w-44").mark(
                "backend"
            )
        if remote:
            self.worker.render()
        device = "Worker device" if remote else "Device"
        with setting(device):
            ui.select(
                device_choices(options.device),
                value=options.device,
                on_change=lambda e: self.change(lambda: c.transcription.set_device(e.value)),
            ).props(f'dense outlined aria-label="{device}"').classes("ps-field w-56").mark(
                "compute-device"
            )
        if c.transcription.offers_apple_gpu and not remote:
            apple_gpu_switch(self._w, self.change)
        self._model(options.language, options.model)
        with ui.element("div").classes("ps-setting w-full"):
            with ui.element("div").classes("flex-1 min-w-0"):
                with ui.row().classes("items-center gap-1.5 no-wrap"):
                    ui.label("Separate speakers")
                    help_tip(
                        "Tells the voices apart. Needs a free Hugging Face token, once.",
                        "About Separate speakers",
                    )
                if c.speakers.token_stored() and not self.speakers.replacing:
                    self.speakers.stored()
            ui.switch(
                value=options.diarize,
                on_change=lambda e: self._diarize(enabled=e.value),
            ).props('dense aria-label="Separate speakers"').mark("diarize")
        self.speakers.render()

    def _diarize(self, *, enabled: bool) -> None:
        self.change(lambda: self._w.c.transcription.set_diarize(enabled=enabled))
        _ = self.speakers.render.refresh()  # the setup shows while the token is missing

    def _model(self, language: str, model: str) -> None:
        c = self._w.c
        with setting("Language and model", tip=preset(model).note):
            ui.select(
                dict(LANGUAGES),
                value=language,
                on_change=lambda e: self.change(
                    lambda: c.transcription.set_language(e.value), rerender=True
                ),
            ).props('dense outlined aria-label="Language"').classes("ps-field w-32").mark(
                "language"
            )
            ui.select(
                {p.id: p.name for p in presets_for(language)},
                value=model,
                on_change=lambda e: self.change(
                    lambda: c.transcription.set_model(e.value), rerender=True
                ),
            ).props('dense outlined aria-label="Model"').classes("ps-field w-72").mark("model")
