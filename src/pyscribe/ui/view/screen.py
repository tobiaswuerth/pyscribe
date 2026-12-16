from pyscribe.ui.control.window import Area
from pyscribe.ui.view.window import Window

SCREEN_EVENT = "pyscribe-screen"
_SIDES = ("x", "y", "width", "height")


def _area(report: object) -> Area | None:
    if not isinstance(report, dict):
        return None
    try:
        x, y, width, height = (int(report[side]) for side in _SIDES)
    except (KeyError, TypeError, ValueError):
        return None
    return Area(x=x, y=y, width=width, height=height)


def fit_to_screen(w: Window, report: object) -> None:
    screen = _area(report)
    placed = w.c.window.placed_on(screen) if screen is not None else None
    if placed is not None and w.placing is not None:
        w.placing.place(placed.x, placed.y, placed.width, placed.height)
