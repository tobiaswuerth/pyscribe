from collections.abc import Sequence

from nicegui import ui

from pyscribe.domain.cut_edit import State

STATES: tuple[State, ...] = ("included", "selected", "excluded")
WAVE_HEIGHT = 26


def wave_path(
    peaks: Sequence[float], *, height: float = WAVE_HEIGHT, loudest: float | None = None
) -> str:
    middle = height / 2
    top = loudest or max(peaks, default=0.0) or 1.0
    reaches = (max(1.0, min(peak / top, 1.0) * middle) for peak in peaks)
    return "".join(
        f"M{column}.5 {middle - reach:g}V{middle + reach:g}" for column, reach in enumerate(reaches)
    )


class StateWave:
    """One wave clipped to the parts of each colour: a selection redraws a few rectangles."""

    def __init__(self, columns: int, height: int) -> None:
        self._columns = columns
        self._height = height
        self._paths: list[ui.element] = []
        self._clips: dict[State, ui.element] = {}

    def render(self, marker: str) -> ui.element:
        box = ui.element("div").classes("ps-wave-box").mark(marker)
        with box:
            self._overlay = ui.element("div").classes("ps-parts")
            svg = ui.element("svg").classes("ps-wave-svg")
            svg.props(f'viewBox="0 0 {self._columns} {self._height}" preserveAspectRatio="none"')
            with svg:
                with ui.element("defs"):
                    for state in STATES:
                        self._clips[state] = ui.element("clipPath").props(
                            f'id="pyscribe-clip-{svg.id}-{state}"'
                        )
                for state in STATES:
                    with ui.element("g").props(f'clip-path="url(#pyscribe-clip-{svg.id}-{state})"'):
                        self._paths.append(ui.element("path").classes(state))
                        if state == "included":
                            self.played = ui.element("path").classes("played")
                            self.played.style("clip-path: inset(0 100% 0 0)")
                            self._paths.append(self.played)
        return box

    def draw(self, peaks: Sequence[float], *, loudest: float | None = None) -> None:
        drawn = wave_path(peaks, height=self._height, loudest=loudest)
        for path in self._paths:
            path.props["d"] = drawn
            path.update()

    def mark(
        self, parts: Sequence[tuple[float, float, State]], start_s: float, end_s: float
    ) -> None:
        span = end_s - start_s
        for clip in self._clips.values():
            clip.clear()
        self._overlay.clear()
        for first, last, state in parts:
            left, width = (first - start_s) / span, (last - first) / span
            with self._clips[state]:
                ui.element("rect").props(
                    f'x="{left * self._columns:g}" y="0" width="{width * self._columns:g}" '
                    f'height="{self._height}"'
                )
            if state != "included":
                with self._overlay:
                    ui.element("div").classes(f"ps-part {state}").style(
                        f"left: {100 * left:.3f}%; width: {100 * width:.3f}%"
                    )
