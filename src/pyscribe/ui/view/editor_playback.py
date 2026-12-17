import json
from collections.abc import Sequence

from nicegui import ui

from pyscribe.domain.cut_edit import Span
from pyscribe.domain.cuts import Cut
from pyscribe.ui.playback import PLAYBACK_PATH
from pyscribe.ui.view.elements import icon_button, text_button
from pyscribe.ui.view.wave_script import skipped_parts

SPEEDS = (1.0, 1.5, 2.0)
STEP_S = 5


class Speed:
    def __init__(self) -> None:
        self._at = 0

    def render(self, audio: ui.audio, marker: str) -> None:
        self._audio = audio
        self._button = text_button("1\u00d7", self.faster).classes("ps-speed").mark(marker)
        self._button.props('aria-label="Playback speed"')

    def faster(self) -> None:
        self._at = (self._at + 1) % len(SPEEDS)
        speed = SPEEDS[self._at]
        _ = ui.run_javascript(f"getHtmlElement({self._audio.id}).playbackRate = {speed}")
        self._button.set_text(f"{speed:g}\u00d7")


class EditorPlayback:
    def __init__(self, run_id: str) -> None:
        self._run_id = run_id
        self._playing = False
        self._speed = Speed()
        self._cuts: tuple[Cut, ...] = ()

    def render(self) -> None:
        run_id = self._run_id
        self._audio = ui.audio(PLAYBACK_PATH.format(run_id=run_id), controls=False)
        self._audio.props("preload=auto").classes("hidden").mark(f"editor-audio:{run_id}")
        self._audio.on("ended", self._ended)
        back = icon_button("replay_5", f"Back {STEP_S} seconds", lambda: self._step(-STEP_S))
        back.mark(f"back:{run_id}")
        self._button = icon_button("play_arrow", "Play", self.toggle).mark(f"edit-play:{run_id}")
        ahead = icon_button("forward_5", f"Forward {STEP_S} seconds", lambda: self._step(STEP_S))
        ahead.mark(f"forward:{run_id}")
        ui.label("0:00.0").classes("ps-edit-time clock text-xs ps-muted")
        self._speed.render(self._audio, f"edit-speed:{run_id}")

    def skipping(self) -> None:
        self._skip = (
            ui.checkbox("Skip excluded parts while playing", on_change=lambda: self.skip(None))
            .classes("text-xs ps-muted")
            .mark(f"skip:{self._run_id}")
        )

    def toggle(self) -> None:
        self._playing = not self._playing
        if self._playing:
            self._audio.play()
        else:
            self._audio.pause()
        icon, label = ("pause", "Pause") if self._playing else ("play_arrow", "Play")
        self._button.props(f'icon={icon} aria-label="{label}"')

    def at(self, seconds: float | None, loop: Span | None) -> None:
        self._audio.props["data-loop"] = "" if loop is None else json.dumps(list(loop))
        self._audio.update()
        if seconds is not None:
            self._audio.seek(seconds)

    def skip(self, cuts: Sequence[Cut] | None) -> None:
        if cuts is not None:
            self._cuts = tuple(cuts)
        skipped = self._cuts if self._skip.value else ()
        self._audio.props["data-cuts"] = skipped_parts(skipped)
        self._audio.update()

    def _step(self, by_s: int) -> None:
        audio = f"getHtmlElement({self._audio.id})"
        _ = ui.run_javascript(f"{audio}.currentTime = Math.max(0, {audio}.currentTime + {by_s})")

    def _ended(self) -> None:
        self._playing = True
        self.toggle()
