from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from nicegui import ui

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.control.views import Saved
from pyscribe.ui.view.window import Window


def recorder_word(status: RecorderStatus) -> str:
    if status.error is not None:
        return "Stopped"
    return "Paused" if status.state is RecorderState.PAUSED else "Recording"


@dataclass(frozen=True, slots=True)
class _Rail:
    button: ui.button
    glyph: ui.element
    tip: ui.tooltip

    def show(self, *, idle: bool, enabled: bool) -> None:
        label = "Record" if idle else "Stop"
        self.button.set_enabled(enabled)
        self.button.props(f'aria-label="{label}"')
        self.tip.set_text(label)
        self.glyph.classes(add=None if idle else "stop", remove="stop" if idle else None)


@dataclass(frozen=True, slots=True)
class _Open:
    record: ui.button
    block: ui.element
    dot: ui.element
    word: ui.label
    clock: ui.label
    pause: ui.button
    stop: ui.button
    notice: ui.element
    notice_text: ui.label


class RecorderControls:
    def __init__(
        self,
        w: Window,
        chosen: Callable[[str], None],
        after: Callable[[], Awaitable[None]],
    ) -> None:
        self._w = w
        self._chosen = chosen
        self._after = after
        # Filled as the panel and its rail are drawn; a window draws each once.
        self._panels: list[_Open] = []
        self._rails: list[_Rail] = []
        w.background.listeners.append(self.update)

    def render(self) -> None:
        record = (
            ui.button("Record", icon="fiber_manual_record", on_click=self.start, color=None)
            .props("unelevated no-caps")
            .classes("ps-record")
            .mark("start")
        )
        with ui.column().classes("ps-recording gap-3 w-full") as block:
            with ui.row().classes("items-center no-wrap gap-2.5 w-full"):
                dot = ui.element("span").classes("ps-live-dot").mark("rec-dot")
                word = ui.label().classes("text-sm font-semibold").mark("rec-word")
                ui.space()
                clock = ui.label().classes("clock text-2xl font-semibold").mark("clock")
            with ui.element("div").classes("grid grid-cols-2 gap-2 w-full"):
                pause = ui.button("Pause", icon="pause", on_click=self.pause_or_resume, color=None)
                pause.props("unelevated no-caps").classes("ps-btn ps-quiet ps-big").mark("pause")
                stop = ui.button("Stop", icon="stop", on_click=self.stop, color=None)
                stop.props("unelevated no-caps").classes("ps-btn ps-danger ps-big").mark("stop")
        with (
            ui.row()
            .classes("ps-notice items-center no-wrap gap-2 w-full mt-3")
            .mark("recorder-notice") as notice
        ):
            ui.icon("warning")
            notice_text = ui.label()
        self._panels = [_Open(record, block, dot, word, clock, pause, stop, notice, notice_text)]
        self.update()
        self.show_status(self._w.c.recording.status())

    def render_rail(self) -> None:
        rail = (
            ui.button(on_click=self.start_or_stop, color=None)
            .props('round unelevated aria-label="Record"')
            .classes("ps-icon")
            .style("width: 38px; height: 38px; background: var(--ps-seg)")
            .mark("rail-record")
        )
        with rail:
            glyph = ui.element("span").classes("ps-dot-rec")
            tip = ui.tooltip("Record")
        self._rails = [_Rail(rail, glyph, tip)]
        self.update()

    def update(self) -> None:
        # The buttons stay the same elements, so focus stays.
        recording = self._w.c.recording
        status = recording.status()
        idle = status.state is RecorderState.IDLE
        free = not self._w.background.busy.locked()
        for rail in self._rails:
            rail.show(idle=idle, enabled=free and (not idle or bool(recording.recordable())))
        paused = status.state is RecorderState.PAUSED
        for shown in self._panels:
            shown.record.set_enabled(free and idle and bool(recording.recordable()))
            shown.record.set_visibility(idle)
            shown.block.set_visibility(not idle)
            shown.pause.set_text("Resume" if paused else "Pause")
            shown.pause.props(f"icon={'play_arrow' if paused else 'pause'}")
            shown.pause.set_enabled(free and not idle and status.error is None)
            shown.stop.set_enabled(free and not idle)

    def show_status(self, status: RecorderStatus) -> None:
        live = status.state is RecorderState.RECORDING and status.error is None
        alarm = live or status.error is not None
        for shown in self._panels:
            shown.notice_text.set_text(status.notice or "")
            shown.notice.set_visibility(status.notice is not None)
            shown.clock.set_text(format_duration(status.elapsed_s))
            shown.word.set_text(recorder_word(status))
            shown.word.classes(
                add="ps-error" if alarm else "ps-muted", remove="ps-muted" if alarm else "ps-error"
            )
            shown.dot.classes(add=None if live else "still", remove="still" if live else None)

    async def start_or_stop(self) -> None:
        if self._w.c.recording.status().state is RecorderState.IDLE:
            await self.start()
        else:
            await self.stop()

    async def start(self) -> None:
        background = self._w.background
        if background.busy.locked():  # a second press of a button that is about to be disabled
            return
        run_id = await background.offload(self._w.c.recording.start)
        if run_id is not None:
            self._chosen(run_id)
        await self._after()

    async def pause_or_resume(self) -> None:
        background = self._w.background
        if background.busy.locked():
            return
        await background.offload(self._w.c.recording.pause_or_resume)
        await self._after()

    async def stop(self) -> None:
        background = self._w.background
        if background.busy.locked():
            return
        saved = await background.offload(self._w.c.recording.stop)
        if saved is not None:
            self.show_saved(saved)
        await self._after()

    def show_saved(self, saved: Saved) -> None:
        self._chosen(saved.info.id)
        if saved.problem:
            self._w.feedback.notify(saved.problem, kind="warning", timeout=0, close_button="OK")
