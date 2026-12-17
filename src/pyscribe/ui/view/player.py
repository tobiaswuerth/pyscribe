from nicegui import run, ui
from nicegui.events import GenericEventArguments

from pyscribe.domain.cuts import Cut
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.playback import PLAYBACK_PATH
from pyscribe.ui.view.elements import icon_button, text_button
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.part_cuts import SEEK_UNLESS_DRAGGED, PartCuts
from pyscribe.ui.view.window import Window

WAVE_COLUMNS = 220
WAVE_HEIGHT = 26
SPEEDS = (1.0, 1.5, 2.0)


def wave_path(peaks: list[float]) -> str:
    middle = WAVE_HEIGHT / 2
    loudest = max(peaks, default=0.0) or 1.0
    reaches = (max(1.0, peak / loudest * middle) for peak in peaks)
    return "".join(
        f"M{column}.5 {middle - reach:g}V{middle + reach:g}" for column, reach in enumerate(reaches)
    )


class Player:
    def __init__(self, w: Window, run_id: str, duration_s: float, cuts: tuple[Cut, ...]) -> None:
        self._w = w
        self.cuts = PartCuts(w, run_id, duration_s, cuts)
        self._run_id = run_id
        self._duration_s = duration_s
        self._playing = False
        self._speed = 0

    def render(self) -> None:
        run_id = self._run_id
        with ui.row().classes("items-center no-wrap gap-3 w-full").mark(f"player:{run_id}"):
            self._audio = ui.audio(PLAYBACK_PATH.format(run_id=run_id), controls=False)
            self._audio.props("preload=none").classes("hidden").mark(f"audio:{run_id}")
            self._audio.on(
                "timeupdate",
                lambda e: self._show_time(float(e.args)),
                js_handler="(e) => emit(e.target.currentTime)",  # the media event carries no time
                throttle=0.25,
            )
            self._audio.on("ended", self._ended)
            self._audio.on("error", self._failed)
            self._button = icon_button("play_arrow", "Play", self.toggle).mark(f"play:{run_id}")
            self._time = ui.label("0:00").classes("clock text-xs ps-muted w-10 text-right")
            svg = ui.element("svg").classes("ps-wave").mark(f"wave:{run_id}")
            svg.props(f'viewBox="0 0 {WAVE_COLUMNS} {WAVE_HEIGHT}" preserveAspectRatio="none"')
            svg.on("click", self._seek, js_handler=SEEK_UNLESS_DRAGGED)
            with svg:
                self._rest = ui.element("path").classes("rest")
                self._played = ui.element("path").classes("played")
                self._played.style("clip-path: inset(0 100% 0 0)")
                self.cuts.shade()
            self.cuts.follow(svg, self._audio)
            ui.label(format_duration(self._duration_s)).classes("clock text-xs ps-muted")
            self._rate = text_button("1\u00d7", self.faster).mark(f"speed:{run_id}")
            self._rate.props('aria-label="Playback speed"')
        self.cuts.bar()
        ui.timer(0, self._draw, once=True)  # a long recording takes a while to read

    async def _draw(self) -> None:
        playback, run_id = self._w.c.playback, self._run_id
        try:
            peaks = await run.io_bound(lambda: playback.waveform(run_id, width=WAVE_COLUMNS))
        except USER_ERRORS:
            peaks = []  # the player still plays what it can; the wave stays empty
        drawn = wave_path(peaks)
        for path in (self._rest, self._played):
            path.props["d"] = drawn
            path.update()

    def toggle(self) -> None:
        self._playing = not self._playing
        if self._playing:
            self._audio.play()
        else:
            self._audio.pause()
        self._show_playing()

    def faster(self) -> None:
        self._speed = (self._speed + 1) % len(SPEEDS)
        speed = SPEEDS[self._speed]
        _ = ui.run_javascript(f"getHtmlElement({self._audio.id}).playbackRate = {speed}")
        self._rate.set_text(f"{speed:g}\u00d7")

    def _seek(self, event: GenericEventArguments) -> None:
        seconds = min(1.0, max(0.0, float(event.args))) * self._duration_s
        self._audio.seek(seconds)
        self._show_time(seconds)  # at once, not when the audio gets there
        if not self._playing:
            self.toggle()

    def _show_time(self, seconds: float) -> None:
        self._time.set_text(format_duration(seconds))
        left = 100 - min(100.0, 100 * seconds / self._duration_s) if self._duration_s else 100
        self._played.style(f"clip-path: inset(0 {left:.2f}% 0 0)")

    def _ended(self) -> None:
        self._playing = False
        self._show_playing()

    def _failed(self) -> None:
        self._ended()
        self._w.feedback.notify("The audio of this recording cannot be played.", kind="negative")

    def _show_playing(self) -> None:
        icon, label = ("pause", "Pause") if self._playing else ("play_arrow", "Play")
        self._button.props(f'icon={icon} aria-label="{label}"')
