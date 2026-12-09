"""The header's recorder controls and clock, and the chip that says setup is needed."""

from collections.abc import Awaitable, Callable

from nicegui import ui

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.ui.control.views import Saved
from pyscribe.ui.view.describe import clock_text
from pyscribe.ui.view.window import Window


class RecorderControls:
    """Record, Pause or Resume, Stop and the clock; the buttons stay the same elements."""

    def __init__(
        self,
        w: Window,
        chosen: Callable[[str], None],
        after: Callable[[], Awaitable[None]],
    ) -> None:
        """`chosen` selects a recording; `after` brings the window up to date after a press."""
        self._w = w
        self._chosen = chosen
        self._after = after
        w.background.listeners.append(self.update)

    def render(self) -> None:
        self.record_button = ui.button("Record", icon="fiber_manual_record", on_click=self.start)
        self.record_button.props("color=negative unelevated rounded no-caps").mark("start")
        self.pause_button = ui.button("Pause", icon="pause", on_click=self.pause_or_resume)
        self.pause_button.props("outline rounded no-caps").mark("pause")
        self.stop_button = ui.button("Stop", icon="stop", on_click=self.stop)
        self.stop_button.props("outline rounded no-caps").mark("stop")
        self.update()
        self.clock = (
            ui.label(clock_text(self._w.c.recording.status()))
            .classes("clock text-base ml-2")
            .mark("clock")
        )

    def update(self) -> None:
        """Show what the recorder allows; the buttons stay the same elements, so focus stays."""
        recording = self._w.c.recording
        state = recording.status().state
        idle = state is RecorderState.IDLE
        free = not self._w.background.busy.locked()
        self.record_button.set_enabled(free and idle and bool(recording.recordable()))
        paused = state is RecorderState.PAUSED
        self.pause_button.set_text("Resume" if paused else "Pause")
        self.pause_button.props(f"icon={'play_arrow' if paused else 'pause'}")
        self.pause_button.set_enabled(free and not idle)
        self.stop_button.set_enabled(free and not idle)

    def show_clock(self, status: RecorderStatus) -> None:
        self.clock.set_text(clock_text(status))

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
        """Show a stored recording as done, and what to fix if it was not transcribed."""
        self._chosen(saved.info.id)
        if saved.problem:
            self._w.feedback.notify(saved.problem, kind="warning", timeout=0, close_button="OK")
