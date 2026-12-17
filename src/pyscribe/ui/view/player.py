from collections.abc import Callable

from nicegui import run, ui
from nicegui.events import GenericEventArguments

from pyscribe.domain.cut_edit import segments
from pyscribe.domain.cuts import Cut
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.playback import PLAYBACK_PATH
from pyscribe.ui.view.audio_editor import opener
from pyscribe.ui.view.editor_playback import Speed
from pyscribe.ui.view.elements import icon_button
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.wave import WAVE_HEIGHT, StateWave
from pyscribe.ui.view.wave_script import skipped_parts
from pyscribe.ui.view.window import Window

WAVE_COLUMNS = 220
_SEEK = """(e) => {
  const box = e.currentTarget.getBoundingClientRect();
  emit((e.clientX - box.left) / box.width);
}"""


class Player:
    def __init__(
        self,
        w: Window,
        run_id: str,
        duration_s: float,
        cuts: tuple[Cut, ...],
        title: Callable[[], str],
    ) -> None:
        self._w = w
        self._cuts = cuts
        self._wave = StateWave(WAVE_COLUMNS, WAVE_HEIGHT)
        self._edit = opener(w, run_id, duration_s, lambda: self._cuts, title)
        self._run_id = run_id
        self._duration_s = duration_s
        self._playing = False
        self._speed = Speed()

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
            wave = self._wave.render(f"wave:{run_id}").classes("ps-wave")
            wave.on("click", self._seek, js_handler=_SEEK)
            ui.label(format_duration(self._duration_s)).classes("clock text-xs ps-muted")
            self._speed.render(self._audio, f"speed:{run_id}")
            if self._duration_s > 0:
                icon_button("edit", "Edit audio", self._edit).mark(f"edit-audio:{run_id}")
        self.show(self._cuts, force=True)
        ui.timer(0, self._draw, once=True)  # a long recording takes a while to read

    async def _draw(self) -> None:
        playback, run_id = self._w.c.playback, self._run_id
        try:
            peaks = await run.io_bound(lambda: playback.waveform(run_id, width=WAVE_COLUMNS))
        except USER_ERRORS:
            peaks = []  # the player still plays what it can; the wave stays empty
        self._wave.draw(peaks)

    def show(self, cuts: tuple[Cut, ...], *, force: bool = False) -> None:
        if cuts == self._cuts and not force:
            return
        self._cuts = cuts
        self._audio.props["data-cuts"] = skipped_parts(cuts)
        self._audio.update()
        self._wave.mark(segments(cuts, None, 0.0, self._duration_s), 0.0, self._duration_s)

    def toggle(self) -> None:
        self._playing = not self._playing
        if self._playing:
            self._audio.play()
        else:
            self._audio.pause()
        self._show_playing()

    def _seek(self, event: GenericEventArguments) -> None:
        seconds = min(1.0, max(0.0, float(event.args))) * self._duration_s
        self._audio.seek(seconds)
        self._show_time(seconds)  # at once, not when the audio gets there
        if not self._playing:
            self.toggle()

    def _show_time(self, seconds: float) -> None:
        self._time.set_text(format_duration(seconds))
        left = 100 - min(100.0, 100 * seconds / self._duration_s) if self._duration_s else 100
        self._wave.played.style(f"clip-path: inset(0 {left:.2f}% 0 0)")

    def _ended(self) -> None:
        self._playing = False
        self._show_playing()

    def _failed(self) -> None:
        self._ended()
        self._w.feedback.notify("The audio of this recording cannot be played.", kind="negative")

    def _show_playing(self) -> None:
        icon, label = ("pause", "Pause") if self._playing else ("play_arrow", "Play")
        self._button.props(f'icon={icon} aria-label="{label}"')
