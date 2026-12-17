"""SVG paths built from numbers alone, so nothing a device is named goes into markup."""

import math
from collections.abc import Sequence

from nicegui import ui

from pyscribe.domain.devices import RecorderState
from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.window import Window

LANE_COLUMNS = 240
LANE_SPAN_S = 60.0
LANE_HEIGHT = 32
FLOOR_DB = -60.0


def level(peak: float) -> float:
    if peak <= 0:
        return 0.0
    return min(1.0, max(0.0, 1.0 - 20.0 * math.log10(peak) / FLOOR_DB))


def lane_path(peaks: Sequence[float]) -> str:
    middle = LANE_HEIGHT / 2
    reaches = (max(0.5, level(peak) * middle) for peak in peaks)
    return "".join(
        f"M{column}.5 {middle - reach:g}V{middle + reach:g}" for column, reach in enumerate(reaches)
    )


class RecordingLanes:
    def __init__(self, w: Window) -> None:
        self._w = w
        self._waves: dict[str, tuple[ui.element, str]] = {}
        self._lanes: list[ui.element] = []

    def clear(self) -> None:
        self._waves, self._lanes = {}, []

    def render(self) -> None:
        lanes = self._w.c.recording.lanes(width=LANE_COLUMNS, span_s=LANE_SPAN_S)
        frame = ui.column().classes("w-full gap-1 px-4 py-3 border-t border-[var(--ps-line)]")
        with frame.mark("lanes"):
            for lane in lanes:
                marker = device_marker(lane.device_id)
                ui.label(lane.name).classes("text-xs ps-muted ellipsis w-full")
                with (
                    ui.element("svg")
                    .props(f'viewBox="0 0 {LANE_COLUMNS} {LANE_HEIGHT}" preserveAspectRatio="none"')
                    .classes("ps-lane")
                    .mark(f"lane:{marker}") as svg
                ):
                    self._lanes.append(svg)
                    ui.element("line").props(
                        f'x1="0" y1="{LANE_HEIGHT / 2:g}" x2="{LANE_COLUMNS}" '
                        f'y2="{LANE_HEIGHT / 2:g}" vector-effect="non-scaling-stroke"'
                    )
                    drawn = lane_path(lane.peaks)
                    wave = ui.element("path").props('vector-effect="non-scaling-stroke"')
                    wave.props["d"] = drawn
                    self._waves[lane.device_id] = (
                        wave.mark(f"lane-wave:{marker}"),
                        drawn,
                    )

    def update(self) -> None:
        if not self._waves:
            return
        paused = self._w.c.recording.status().state is RecorderState.PAUSED
        for svg in self._lanes:
            svg.classes(add="still" if paused else None, remove=None if paused else "still")
        lanes = self._w.c.recording.lanes(width=LANE_COLUMNS, span_s=LANE_SPAN_S)
        for lane in lanes:
            shown = self._waves.get(lane.device_id)
            drawn = lane_path(lane.peaks)
            if shown is not None and shown[1] != drawn:
                shown[0].props["d"] = drawn
                shown[0].update()
                self._waves[lane.device_id] = (shown[0], drawn)
