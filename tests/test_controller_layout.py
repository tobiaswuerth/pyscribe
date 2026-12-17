import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import rebuilt, running_controller
from fakes import FakeClock
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.storage.settings import PanelLayout, PanelState, SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.layout import (
    FOLD_ORDER,
    MAIN_NARROWEST,
    PANEL_NARROWEST,
    PANEL_WIDEST,
    RAIL_PX,
    Panel,
    folded_for_space,
)


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def test_both_panels_start_open_at_their_widths(controller: AppController) -> None:
    assert controller.layout.current == PanelLayout(
        recordings=PanelState(width=288, open=True), recorder=PanelState(width=272, open=True)
    )


def test_a_panel_keeps_the_width_it_was_given_within_its_limits(
    controller: AppController,
) -> None:
    layout = controller.layout

    layout.set_width("recordings", 300.6)
    layout.set_width("recorder", 9999)
    assert (layout.panel("recordings").width, layout.panel("recorder").width) == (301, PANEL_WIDEST)
    layout.set_width("recorder", 3)
    assert layout.panel("recorder").width == PANEL_NARROWEST
    assert layout.panel("recordings").width == 301

    assert rebuilt(controller._s).layout.current == layout.current


def test_a_width_changes_its_own_panel_alone(controller: AppController) -> None:
    layout = controller.layout
    layout.set_open("recorder", is_open=False)

    layout.set_width("recorder", 330)

    assert layout.panel("recorder") == PanelState(width=330, open=False)
    assert layout.panel("recordings") == PanelState(width=288, open=True)


def test_a_closed_panel_stays_closed_after_a_restart(controller: AppController) -> None:
    controller.layout.set_open("recorder", is_open=False)

    again = rebuilt(controller._s).layout
    assert (again.panel("recordings").open, again.panel("recorder").open) == (True, False)


def test_a_stored_width_out_of_its_limits_is_shown_within_them(controller: AppController) -> None:
    store = controller._s.settings_store
    assert isinstance(store, SettingsStore)
    data = json.loads(store.path.read_text(encoding="utf-8"))
    data["layout"] = {"recordings": {"width": 5000}, "recorder": {"width": -20, "open": False}}
    store.path.write_text(json.dumps(data), encoding="utf-8")

    shown = rebuilt(controller._s).layout
    assert (shown.panel("recordings").width, shown.panel("recorder").width) == (
        PANEL_WIDEST,
        PANEL_NARROWEST,
    )
    assert not shown.panel("recorder").open


OPEN = PanelLayout()


@pytest.mark.parametrize(
    ("window", "folded"),
    [
        (1300, set()),
        (1280, set()),
        (1100, {"recordings"}),
        (900, {"recordings", "recorder"}),
        (400, {"recordings", "recorder"}),
    ],
)
def test_a_narrow_window_folds_the_recordings_first_then_the_recorder(
    window: int, folded: set[Panel]
) -> None:
    assert folded_for_space(window, OPEN) == folded


def test_the_main_area_keeps_room_for_five_steps_of_120_px_and_their_margins() -> None:
    assert folded_for_space(288 + 272 + 700, OPEN) == set()
    assert folded_for_space(288 + 272 + 699, OPEN) == {"recordings"}


def test_a_panel_folded_by_hand_is_not_folded_again_and_leaves_room() -> None:
    closed = OPEN.model_copy(update={"recordings": PanelState(width=288, open=False)})

    assert folded_for_space(1100, closed) == set()
    assert folded_for_space(900, closed) == {"recorder"}


def test_a_panel_folded_first_stays_folded_when_the_next_must_fold_too() -> None:
    layout = PanelLayout(
        recordings=PanelState(width=220, open=True), recorder=PanelState(width=221, open=True)
    )

    assert folded_for_space(968, layout) == {"recordings", "recorder"}
    assert folded_for_space(1000, layout) == {"recordings"}


def test_a_panel_opened_by_hand_stays_open_however_narrow() -> None:
    assert folded_for_space(900, OPEN, opened_by_hand="recordings") == {"recorder"}
    assert folded_for_space(400, OPEN, opened_by_hand="recorder") == {"recordings"}


def _taken(layout: PanelLayout, folded: frozenset[Panel]) -> int:
    sides: dict[Panel, PanelState] = {"recordings": layout.recordings, "recorder": layout.recorder}
    return sum(
        RAIL_PX if not state.open or panel in folded else state.width
        for panel, state in sides.items()
    )


_LAYOUTS = st.builds(
    lambda left, right: PanelLayout(recordings=left, recorder=right),
    *[st.builds(PanelState, width=st.integers(PANEL_NARROWEST, PANEL_WIDEST), open=st.booleans())]
    * 2,
)
_PINNED = st.sampled_from([None, "recordings", "recorder"])


@given(st.integers(0, 4000), st.integers(0, 400), _LAYOUTS, _PINNED)
def test_a_wider_window_never_folds_more_and_each_fold_was_needed(
    window: int, wider: int, layout: PanelLayout, pinned: Panel | None
) -> None:
    folded = folded_for_space(window, layout, opened_by_hand=pinned)

    assert folded_for_space(window + wider, layout, opened_by_hand=pinned) <= folded
    sides = {"recordings": layout.recordings, "recorder": layout.recorder}
    assert all(sides[panel].open and panel != pinned for panel in folded)
    if folded:
        last = max(folded, key=FOLD_ORDER.index)
        assert window - _taken(layout, folded - {last}) < MAIN_NARROWEST
    if "recorder" in folded and layout.recordings.open and pinned != "recordings":
        assert "recordings" in folded
    foldable = {p for p, state in sides.items() if state.open and p != pinned}
    assert window - _taken(layout, folded) >= MAIN_NARROWEST or folded == foldable
