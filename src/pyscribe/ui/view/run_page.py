from dataclasses import dataclass
from functools import partial

from nicegui import ui

from pyscribe.domain.cuts import Cut
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.transcription import PRESETS
from pyscribe.ui.control.automation import Automation
from pyscribe.ui.control.stages import RECORD, TRANSCRIBE, StageState, stage_states
from pyscribe.ui.control.views import RunDetails, RunView
from pyscribe.ui.formatting import format_bytes, stage_text
from pyscribe.ui.view.describe import credited, short_date, shown_title, sources
from pyscribe.ui.view.lanes import RecordingLanes
from pyscribe.ui.view.player import Player
from pyscribe.ui.view.process import StepLabels, steps
from pyscribe.ui.view.step_actions import StepActions
from pyscribe.ui.view.step_text import Moment, StepText, step_texts, transcribing
from pyscribe.ui.view.tabs import NoteTabs
from pyscribe.ui.view.user_notes import UserNotesField
from pyscribe.ui.view.window import Window

_MODEL_NAMES = {p.id: p.name for p in PRESETS}


@dataclass(frozen=True, slots=True)
class _Progress:
    run_id: str
    fill: ui.element
    labels: StepLabels
    tip: ui.tooltip


@dataclass(frozen=True, slots=True)
class AutomaticSummary:
    problem: str | None
    summarizing: bool


def automatic_summary(automatic: Automation, view: RunView) -> AutomaticSummary:
    return AutomaticSummary(
        automatic.problem(view.id, view.notes.summary), automatic.summarizing == view.id
    )


@dataclass(frozen=True, slots=True)
class Shown:
    view: RunView
    details: RunDetails | None
    automatic: AutomaticSummary
    summarizing: bool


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


def _playable(shown: Shown) -> tuple[str, float] | None:
    view, details = shown.view, shown.details
    if (
        view.recording is None
        and view.has_audio
        and view.info is not None
        and details is not None
        and details.audio_bytes
    ):
        return view.id, view.info.duration_s
    return None


def _cuts(shown: Shown) -> tuple[Cut, ...]:
    return () if shown.view.info is None else shown.view.info.cuts


def _step_texts(
    w: Window, shown: Shown, states: tuple[StageState, ...], recorded_s: float
) -> tuple[StepText, ...]:
    view, details, c = shown.view, shown.details, w.c
    return step_texts(view, states, details, c.settings, Moment(c.now(), recorded_s))


class RunPage:
    """One recording; drawn again in parts as it changes, so that its player plays on."""

    _shown: Shown
    _card: ui.column

    def __init__(self, w: Window, actions: StepActions, user_notes: UserNotesField) -> None:
        self._w = w
        self._actions = actions
        self._played: tuple[str, float] | None = None
        self._player: Player | None = None
        self._progress: _Progress | None = None
        self._recording: tuple[tuple[StageState, ...], StepLabels] | None = None
        self._user_notes = user_notes
        self.tabs = NoteTabs(self.below.refresh, user_notes)
        self.lanes = RecordingLanes(w)

    def render(self, shown: Shown) -> None:
        self._shown, self._played = shown, _playable(shown)
        self.above()
        card = ui.column().classes("ps-card w-full gap-0 mt-5 overflow-hidden")
        with card.mark(f"card:{shown.view.id}") as self._card:
            self.process()
            self.player()
        self.below()

    def update(self, shown: Shown) -> None:
        self._shown = shown
        _ = self.above.refresh()
        _ = self.process.refresh()
        if not self._user_notes.busy():  # it keeps the text and focus of the field
            _ = self.below.refresh()
        if _playable(shown) != self._played:
            self._played = _playable(shown)
            _ = self.player.refresh()
        elif self._player is not None:  # a change of the parts excluded leaves the audio playing
            self._player.show(_cuts(shown))

    @ui.refreshable_method
    def above(self) -> None:
        meta(self._shown.view, self._shown.details, year=self._w.c.now().year)

    @ui.refreshable_method
    def process(self) -> None:
        self._progress = None
        self.lanes.clear()
        view = self._shown.view
        states = stage_states(view, summarizing=self._shown.summarizing)
        recording = view.recording is not None
        recorded = self._w.c.recording.status().elapsed_s if recording else 0.0
        texts = _step_texts(self._w, self._shown, states, recorded)
        failed = states[TRANSCRIBE] == "failed"
        self._card.classes(add="failed" if failed else None, remove=None if failed else "failed")
        labels = steps(view, states, texts, self._actions, partial(self.bar, view.id))
        self._recording = (states, labels[RECORD]) if recording else None
        if failed and view.status is not None and view.status.error:
            with ui.column().classes("w-full gap-1 px-5 py-3 border-t border-[var(--ps-line)]"):
                ui.label("Transcription failed.").classes("text-[13px] font-semibold ps-error")
                ui.label(view.status.error).classes("text-xs ps-muted whitespace-pre-wrap").mark(
                    f"error:{view.id}"
                )
        if view.recording is not None:
            self.lanes.render()

    @ui.refreshable_method
    def player(self) -> None:
        self._player = None
        if self._played is not None:
            run_id, duration_s = self._played
            with ui.element("div").classes("w-full px-4 py-3 border-t border-[var(--ps-line)]"):
                self._player = Player(
                    self._w,
                    run_id,
                    duration_s,
                    _cuts(self._shown),
                    lambda: shown_title(self._shown.view, year=self._w.c.now().year),
                )
                self._player.render()

    @ui.refreshable_method
    def below(self) -> None:
        view, details = self._shown.view, self._shown.details
        auto_transcribe = self._w.c.settings.transcription.auto_transcribe
        hints(view, self._shown.automatic, auto_transcribe=auto_transcribe)
        self.tabs.render(view, details)

    def bar(self, run_id: str, status: JobStatus, labels: StepLabels) -> None:
        with ui.element("div").classes("ps-progress"):
            fill = ui.element("div").style(f"width: {status.progress * 100:.1f}%")
        with labels.details[0]:
            tip = ui.tooltip(stage_text(status))
        self._progress = _Progress(run_id, fill.mark(f"progress:{run_id}"), labels, tip)

    def update_recording(self, elapsed_s: float) -> None:
        if self._recording is None:
            return
        states, labels = self._recording
        text = _step_texts(self._w, self._shown, states, elapsed_s)[RECORD]
        for label, part in zip(labels.details, text.detail, strict=True):
            label.set_text(part.text)

    def update_progress(self, statuses: dict[str, JobStatus]) -> None:
        shown = self._progress
        current = statuses.get(shown.run_id) if shown is not None else None
        if shown is None or current is None:
            return
        shown.fill.style(f"width: {current.progress * 100:.1f}%")
        name, detail = transcribing(current)
        shown.labels.name.set_text(name)
        shown.labels.details[0].set_text(detail)
        shown.tip.set_text(stage_text(current))
