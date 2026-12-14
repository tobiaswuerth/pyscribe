from collections.abc import Awaitable, Callable

from nicegui import ui

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.ui.control.views import Saved
from pyscribe.ui.view.describe import clock_text
from pyscribe.ui.view.window import Window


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
        w.background.listeners.append(self.update)

    def render(self) -> None:
        self.record_button = ui.button(
            "Start recording", icon="fiber_manual_record", on_click=self.start
        )
        self.record_button.props("color=negative unelevated rounded no-caps").mark("start")
        self.dot = ui.element("span").classes("rec-dot ml-2").mark("rec-dot")
        self.clock = ui.label().classes("clock text-base mr-2").mark("clock")
        self.pause_button = ui.button("Pause", icon="pause", on_click=self.pause_or_resume)
        self.pause_button.props("outline rounded no-caps").mark("pause")
        self.stop_button = ui.button("Stop", icon="stop", on_click=self.stop)
        self.stop_button.props("color=negative unelevated rounded no-caps").mark("stop")
        self.update()

    def render_notice(self) -> None:
        with (
            ui.row()
            .classes("ps-notice items-center no-wrap gap-2 w-full")
            .mark("recorder-notice") as self.notice
        ):
            ui.icon("warning")
            self.notice_text = ui.label()
        self.show_status(self._w.c.recording.status())

    def update(self) -> None:
        # The buttons stay the same elements, so focus stays.
        recording = self._w.c.recording
        state = recording.status().state
        idle = state is RecorderState.IDLE
        free = not self._w.background.busy.locked()
        self.record_button.set_enabled(free and idle and bool(recording.recordable()))
        self.record_button.set_visibility(idle)
        self.pause_button.set_visibility(not idle)
        self.stop_button.set_visibility(not idle)
        paused = state is RecorderState.PAUSED
        self.pause_button.set_text("Resume" if paused else "Pause")
        self.pause_button.props(f"icon={'play_arrow' if paused else 'pause'}")
        self.pause_button.set_enabled(free and not idle)
        self.stop_button.set_enabled(free and not idle)

    def show_status(self, status: RecorderStatus) -> None:
        self.clock.set_text(clock_text(status))
        live = status.state is RecorderState.RECORDING and status.error is None
        self.dot.set_visibility(status.state is not RecorderState.IDLE)
        self.dot.classes(add=None if live else "still", remove="still" if live else None)
        self.notice_text.set_text(status.notice or "")
        self.notice.set_visibility(status.notice is not None)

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
